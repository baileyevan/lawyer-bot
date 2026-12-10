"""Milestone 3 AC6-AC10, AC13, AC14: selecting Opinions from a synthetic snapshot."""

import io
import json
from dataclasses import replace

import pytest

from fixtures.cl_scenario import STATUTE, scenario
from fixtures.courtlistener import write_snapshot
from lawyer_bot.ingest.opinion_config import load_selection
from lawyer_bot.ingest.opinion_select import Progress, select_opinions
from lawyer_bot.ingest.statute_cites import StatuteCitationFinder

DAY = "2026-09-30"


def run(tmp_path, config=None, statutes=None, progress=None):
    paths = write_snapshot(tmp_path / "raw", DAY, scenario())
    config = config or replace(load_selection(), per_statute_limit=3)
    statutes = statutes if statutes is not None else [("GA", STATUTE)]
    finder = StatuteCitationFinder(statutes)
    out = tmp_path / "out"
    stats = select_opinions(
        paths,
        out,
        config=config,
        finder=finder,
        statute_areas={STATUTE: ["landlord_tenant"]},
        progress=progress,
    )
    lines = (out / "opinions.jsonl").read_text(encoding="utf-8").splitlines()
    records = {r["cluster_id"]: r for r in map(json.loads, lines)}
    return stats, records, out


@pytest.fixture
def result(tmp_path):
    return run(tmp_path)


def test_counts(result):
    stats, records, _ = result
    assert stats.clusters_read == 16
    assert stats.clusters_kept == 12  # not: criminal, unpublished, blocked, texcrimapp
    assert stats.skipped_no_controlling == 1  # 109 has only a dissent
    assert stats.skipped_short == 1  # 110
    assert stats.skipped_unparsable == 0
    assert (stats.matched_a, stats.matched_b) == (4, 5)
    assert (stats.selected_a, stats.selected_b) == (3, 5)
    assert stats.duplicate_citations == 1
    assert stats.selected == 6
    assert sorted(records) == [101, 102, 104, 112, 114, 117]


def test_filters(result):
    _, records, _ = result
    for dropped in (105, 106, 107, 108, 109, 110, 111, 113):
        assert dropped not in records


def test_rule_a_cap_and_tie_break(result):
    _, records, _ = result
    ranks = {
        cid: [r["rank"] for r in rec["selected_by"] if r["rule"] == "a"]
        for cid, rec in records.items()
    }
    # 101 (50 cites), 114 (40), then 102 and 103 tie at 5: the newer 102 wins the last place.
    assert (ranks[101], ranks[114], ranks[102]) == ([1], [2], [3])
    assert 103 not in records


def test_selected_by_and_practice_areas(result):
    _, records, _ = result
    assert records[101]["selected_by"] == [
        {"rule": "a", "statute": STATUTE, "rank": 1},
        {"rule": "b", "keyword": "security deposit", "state": "GA", "rank": 1},
    ]
    assert records[101]["practice_areas"] == ["landlord_tenant"]
    assert records[112]["selected_by"] == [
        {"rule": "b", "keyword": "debt collector", "state": "GA", "rank": 1}
    ]
    assert records[112]["practice_areas"] == ["debt_consumer"]
    assert records[112]["jurisdiction"] == "federal"
    assert records[112]["covered_states"] == ["GA"]


def test_landmark_without_statute_enters_by_rule_b(result):
    _, records, _ = result
    landmark = records[104]
    assert landmark["statutes"] == []
    assert {"rule": "b", "keyword": "comparative negligence", "state": "CA", "rank": 1} in (
        landmark["selected_by"]
    )
    assert landmark["practice_areas"] == ["personal_injury"]


def test_controlling_text_only(result):
    _, records, out = result
    assert [o["type"] for o in records[104]["opinions"]] == ["020lead"]
    assert [o["opinion_id"] for o in records[101]["opinions"]] == [5101]
    text = (out / "opinions.jsonl").read_text(encoding="utf-8")
    for banned in ("DISSENT TEXT", "CONCURRENCE TEXT", "HEADNOTE", "SYLLABUS", "SUMMARY", "PLAIN"):
        assert banned not in text


def test_citations(result):
    _, records, _ = result
    assert records[101]["citation"] == "300 Ga. 1"
    assert records[101]["citations"] == ["300 Ga. 1", "800 S.E.2d 10", "2016 WL 123"]
    assert records[104]["citation"] == "99 Cal. 3d 501"
    assert records[112]["citation"] == "900 F.3d 1"
    assert records[114]["citation"] == "2010 WL 555"
    assert records[102]["citation"] == "A05A0001 (Ga. Ct. App. 2005-03-01)"
    assert records[117]["citation"] == "CourtListener cluster 117"
    assert records[101]["source_url"] == (
        "https://www.courtlistener.com/opinion/101/alpha-realty-v-bower/"
    )
    assert records[101]["court_name"] == "Supreme Court of Georgia"
    assert records[101]["court_citation"] == "Ga."
    assert records[101]["year"] == 2016


def test_duplicate_citation_keeps_most_cited(result):
    stats, records, _ = result
    assert 116 not in records and 104 in records
    assert any(w.startswith("duplicate citation 99 Cal. 3d 501") for w in stats.warnings)


def test_overrule_statements_recorded(result):
    _, records, _ = result
    [statement] = records[114]["overrules"]
    assert statement["target_cluster_id"] == 102
    assert (statement["form"], statement["scope"]) == ("active", "full")
    assert statement["sentence"] == "We overrule Cedar Homes v. Dunn, S102."


def test_outputs_are_atomic_and_work_file_removed(result):
    _, _, out = result
    assert sorted(p.name for p in out.rglob("*") if p.is_file()) == ["opinions.jsonl"]


def test_per_keyword_cap_and_min_mentions(tmp_path):
    config = replace(load_selection(), per_statute_limit=3, per_keyword_limit=1, min_mentions=1)
    stats, records, _ = run(tmp_path, config)
    assert 116 not in records and stats.duplicate_citations == 0
    # With min_mentions 1, 113's single "negligence" counts, but GA's negligence slot (cap
    # 1) is taken by no one else, so it is selected.
    assert {"rule": "b", "keyword": "negligence", "state": "GA", "rank": 1} in (
        records[113]["selected_by"]
    )


def test_no_ga_statutes_warns_for_other_jurisdictions(tmp_path):
    stats, records, _ = run(tmp_path, statutes=[("CA", "Cal. Civ. Code § 1950.5")])
    assert stats.statutes_used == 0 and stats.matched_a == 0
    assert any("no Statute citation pattern for CA" in w for w in stats.warnings)
    assert all(r["rule"] == "b" for rec in records.values() for r in rec["selected_by"])


def test_progress_lines(tmp_path):
    ticks = iter(range(0, 10**6, 31))
    stream = io.StringIO()
    run(tmp_path, progress=Progress(stream, clock=lambda: next(ticks), interval=30))
    lines = stream.getvalue().splitlines()
    assert lines and all(line.startswith("progress: ") for line in lines)
    assert any("opinions" in line for line in lines)
