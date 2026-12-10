"""Milestone 3 AC15-AC17, AC19-AC21: loading Opinions (needs the db).

Every test runs in a throwaway schema; public.authority and public.piece are never read
or written.
"""

import json
from datetime import date

import psycopg
import pytest

from fixtures.courtlistener import sentences
from fixtures.ga_odt import FakeEmbedder
from lawyer_bot.db import apply_schema
from lawyer_bot.embedding import EmbeddingSetupError
from lawyer_bot.ingest.errors import InputError
from lawyer_bot.ingest.load import StatuteSnapshot, load_snapshot
from lawyer_bot.ingest.models import StatuteSection
from lawyer_bot.ingest.opinion_load import load_opinions

pytestmark = pytest.mark.db

MODEL = "BAAI/bge-m3"
AS_OF = date(2026, 9, 30)
COURTS = {
    "ga": ("Supreme Court of Georgia", "Ga.", "state_supreme", "GA", ["GA"]),
    "gactapp": ("Court of Appeals of Georgia", "Ga. Ct. App.", "state_appellate", "GA", ["GA"]),
    "ca11": ("Eleventh Circuit", "11th Cir.", "federal_appellate", "federal", ["GA"]),
    "cal": ("California Supreme Court", "Cal.", "state_supreme", "CA", ["CA"]),
}


def record(cid, court="ga", day="2010-01-01", paragraphs=None, overrules=()):
    name, cite_string, level, jurisdiction, covered = COURTS[court]
    paragraphs = paragraphs or [sentences(f"c{cid}p{i}", 6) for i in range(4)]
    return {
        "cluster_id": cid,
        "case_name": f"Synthetic{cid} v. Party",
        "court_id": court,
        "court_name": name,
        "court_citation": cite_string,
        "court_level": level,
        "jurisdiction": jurisdiction,
        "covered_states": covered,
        "date_filed": day,
        "year": int(day[:4]),
        "citation": f"{cid} Syn. {cid}",
        "citations": [f"{cid} Syn. {cid}", f"{cid} Syn.2d {cid}"],
        "citation_count": cid,
        "docket_number": f"S{cid}",
        "source_url": f"https://www.courtlistener.com/opinion/{cid}/synthetic/",
        "statutes": [],
        "keywords": {},
        "practice_areas": ["personal_injury"],
        "selected_by": [{"rule": "b", "keyword": "negligence", "state": "GA", "rank": 1}],
        "opinions": [{"opinion_id": cid * 10, "type": "010combined", "paragraphs": paragraphs}],
        "overrules": [
            {"target_cluster_id": t, "form": f, "scope": s, "sentence": f"About {t}."}
            for t, f, s in overrules
        ],
    }


@pytest.fixture
def conn(db_conn):
    apply_schema(db_conn)
    return db_conn


def write(tmp_path, records, name="s1"):
    directory = tmp_path / name
    directory.mkdir(exist_ok=True)
    path = directory / "opinions.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def load(conn, path, embedder=None, max_chars=1000, **kwargs):
    embedder = embedder or FakeEmbedder()
    stats = load_opinions(
        conn,
        path,
        snapshot="2026-09-30",
        as_of_date=AS_OF,
        max_piece_chars=max_chars,
        cache_dir=path.parent,
        embedding_model=MODEL,
        embedder_factory=lambda: embedder,
        **kwargs,
    )
    return stats, embedder


def never():
    raise AssertionError("the model must not be loaded")


def dump(conn, where="TRUE"):
    authorities = conn.execute(
        "SELECT id, kind, jurisdiction, citation, title, source_url, as_of_date, metadata, "
        f"created_at, overruled, overruled_evidence FROM authority WHERE {where} ORDER BY id"
    ).fetchall()
    pieces = conn.execute(
        "SELECT p.id, p.authority_id, p.position, p.text, p.embedding::text, p.metadata "
        f"FROM piece p JOIN authority ON authority.id = p.authority_id WHERE {where} "
        "ORDER BY p.id"
    ).fetchall()
    return authorities, pieces


def test_upsert_metadata_and_pieces_in_order(conn, tmp_path):
    stats, embedder = load(conn, write(tmp_path, [record(1), record(2, "ca11")]))
    assert (stats.loaded, stats.removed, stats.pieces) == (2, 0, 4)
    assert (stats.computed, stats.reused, stats.truncated) == (4, 0, 0)
    row = conn.execute(
        "SELECT kind, jurisdiction, citation, title, source_url, as_of_date, metadata, overruled "
        "FROM authority WHERE citation = '2 Syn. 2'"
    ).fetchone()
    kind, jurisdiction, citation, title, url, as_of, metadata, overruled = row
    assert (kind, jurisdiction, title, as_of, overruled) == (
        "opinion",
        "federal",
        "Synthetic2 v. Party",
        AS_OF,
        False,
    )
    assert url == "https://www.courtlistener.com/opinion/2/synthetic/"
    assert metadata == {
        "cluster_id": 2,
        "opinion_ids": [20],
        "court_id": "ca11",
        "court_name": "Eleventh Circuit",
        "court_level": "federal_appellate",
        "covered_states": ["GA"],
        "date_filed": "2010-01-01",
        "year": 2010,
        "citations": ["2 Syn. 2", "2 Syn.2d 2"],
        "citation_count": 2,
        "docket_number": "S2",
        "practice_areas": ["personal_injury"],
        "selected_by": [{"rule": "b", "keyword": "negligence", "state": "GA", "rank": 1}],
        "snapshot": "2026-09-30",
    }
    pieces = conn.execute(
        "SELECT p.position, p.text, p.metadata, vector_dims(p.embedding) FROM piece p "
        "JOIN authority a ON a.id = p.authority_id WHERE a.citation = '2 Syn. 2' "
        "ORDER BY p.position"
    ).fetchall()
    assert [p[0] for p in pieces] == [0, 1]
    assert all(p[3] == 1024 for p in pieces)
    first = pieces[0][1]
    assert first.startswith("Synthetic2 v. Party, 2 Syn. 2 (11th Cir. 2010)\n\n")
    meta = pieces[1][2]
    assert set(meta) == {
        "case_name",
        "court",
        "court_id",
        "year",
        "citation",
        "source_url",
        "paragraph_start",
        "paragraph_end",
        "opinion_id",
        "text_sha256",
        "embedding_model",
        "embedding_truncated",
    }
    assert (meta["paragraph_start"], meta["paragraph_end"], meta["opinion_id"]) == (2, 3, 20)
    assert meta["court"] == "Eleventh Circuit" and meta["embedding_model"] == MODEL


def insert_other(conn):
    for kind, jurisdiction, citation in (
        ("statute", "GA", "O.C.G.A. § 44-7-34"),
        ("statute", "CA", "Cal. Civ. Code § 1950.5"),
        ("regulation", "federal", "12 C.F.R. § 1006.1"),
    ):
        authority_id = conn.execute(
            "INSERT INTO authority (kind, jurisdiction, citation, source_url, as_of_date) "
            "VALUES (%s, %s, %s, 'https://example.org', '2020-01-01') RETURNING id",
            [kind, jurisdiction, citation],
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO piece (authority_id, position, text) VALUES (%s, 0, 'x')", [authority_id]
        )


def test_refresh_deletes_only_missing_opinions(conn, tmp_path):
    insert_other(conn)
    others = dump(conn, "kind <> 'opinion'")
    load(conn, write(tmp_path, [record(1), record(2), record(3)]))
    stats, _ = load(conn, write(tmp_path, [record(1), record(3, paragraphs=["Changed. " * 80])]))
    assert (stats.loaded, stats.removed) == (2, 1)
    cites = [r[0] for r in conn.execute("SELECT citation FROM authority WHERE kind = 'opinion'")]
    assert sorted(cites) == ["1 Syn. 1", "3 Syn. 3"]
    positions = conn.execute(
        "SELECT p.position FROM piece p JOIN authority a ON a.id = p.authority_id "
        "WHERE a.citation = '3 Syn. 3'"
    ).fetchall()
    assert positions == [(0,)]
    assert dump(conn, "kind <> 'opinion'") == others


def ga_section(number):
    title, chapter, sec = number.split("-", 2)
    return StatuteSection(
        citation=f"O.C.G.A. § {number}",
        number=number,
        heading="Synthetic.",
        text="Text.",
        history=None,
        hierarchy=["Georgia", f"§ {number}"],
        title=title,
        chapter=chapter,
        article=None,
        part=None,
        section=sec,
        source_file="t.odt",
        source_url="https://archive.org/x",
        practice_areas=["landlord_tenant"],
    )


def test_statutes_and_opinions_untouched_by_each_other(conn, tmp_path):
    statutes = StatuteSnapshot(
        "GA", "release86.2022.11", date(2022, 11, 1), [ga_section("44-7-34"), ga_section("9-3-33")]
    )
    load_snapshot(conn, statutes, embedding_model=MODEL, embedder_factory=FakeEmbedder)
    statute_rows = dump(conn, "kind = 'statute'")
    load(conn, write(tmp_path, [record(1), record(2, "gactapp")]))
    assert dump(conn, "kind = 'statute'") == statute_rows
    opinion_rows = dump(conn, "kind = 'opinion'")
    load_snapshot(conn, statutes, embedding_model=MODEL, embedder_factory=never)
    assert dump(conn, "kind = 'opinion'") == opinion_rows
    assert dump(conn, "kind = 'statute'") == statute_rows


def test_rerun_is_idempotent_and_computes_nothing(conn, tmp_path):
    path = write(tmp_path, [record(1), record(2, overrules=[(1, "active", "full")])])
    load(conn, path)
    before = dump(conn)
    stats = load_opinions(
        conn,
        path,
        snapshot="2026-09-30",
        as_of_date=AS_OF,
        max_piece_chars=1000,
        cache_dir=path.parent,
        embedding_model=MODEL,
        embedder_factory=never,
    )
    assert (stats.computed, stats.reused, stats.loaded, stats.removed) == (0, 4, 2, 0)
    assert dump(conn) == before


def test_embeddings_reused_from_database_without_cache(conn, tmp_path):
    load(conn, write(tmp_path, [record(1)], "s1"))
    other = write(tmp_path, [record(1), record(2)], "s2")
    stats, embedder = load(conn, other)
    assert (stats.computed, stats.reused) == (2, 2)
    assert all("Synthetic2" in t for t in embedder.embedded)


def test_empty_selection_refused(conn, tmp_path):
    load(conn, write(tmp_path, [record(1)]))
    before = dump(conn)
    with pytest.raises(InputError, match="selected no Opinions"):
        load(conn, write(tmp_path, [], "empty"), embedder=None)
    assert dump(conn) == before


def test_dimension_mismatch_writes_nothing(conn, tmp_path):
    insert_other(conn)
    before = dump(conn)
    with pytest.raises(EmbeddingSetupError, match="1024"):
        load(conn, write(tmp_path, [record(1)]), FakeEmbedder(dimension=3))
    assert dump(conn) == before


class FailingEmbedder(FakeEmbedder):
    def __init__(self, fail_on_call):
        super().__init__()
        self.calls = 0
        self.fail_on_call = fail_on_call

    def embed(self, texts):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("synthetic crash")
        return super().embed(texts)


def test_cache_resumes_after_interruption(conn, tmp_path):
    path = write(tmp_path, [record(1), record(2), record(3)])  # 6 pieces
    with pytest.raises(RuntimeError):
        load(conn, path, FailingEmbedder(fail_on_call=2), batch_size=2)
    assert conn.execute("SELECT count(*) FROM authority").fetchone()[0] == 0
    stats, embedder = load(conn, path, batch_size=2)
    assert stats.computed == 4 and len(embedder.embedded) == 4
    assert conn.execute("SELECT count(*) FROM piece").fetchone()[0] == 6


def test_batch_size_is_capped(conn, tmp_path):
    with pytest.raises(InputError, match="between 1 and 512"):
        load(conn, write(tmp_path, [record(1)]), batch_size=513)


def marks(conn):
    rows = conn.execute(
        "SELECT metadata->>'cluster_id', overruled, overruled_evidence FROM authority "
        "WHERE kind = 'opinion' ORDER BY (metadata->>'cluster_id')::int"
    ).fetchall()
    return {int(c): (o, e) for c, o, e in rows}


def test_overruled_date_and_court_rules(conn, tmp_path):
    records = [
        record(10, "gactapp", "2005-01-01"),
        record(11, "ga", "2010-01-01", overrules=[(10, "active", "full")]),  # marks 10
        record(20, "ga", "2000-01-01"),
        record(21, "gactapp", "2012-01-01", overrules=[(20, "active", "full")]),  # lower court
        record(30, "ga", "2001-01-01"),
        record(31, "ca11", "2015-01-01", overrules=[(30, "active", "full")]),  # circuit
        record(40, "ga", "2001-01-01"),
        record(41, "gactapp", "2016-01-01", overrules=[(40, "passive", "partial")]),  # reported
        record(50, "ga", "2020-01-01"),
        record(51, "ga", "2001-01-01", overrules=[(50, "active", "full")]),  # earlier
        record(60, "cal", "2001-01-01"),
        record(61, "ga", "2019-01-01", overrules=[(60, "active", "full")]),  # other state
    ]
    stats, _ = load(conn, write(tmp_path, records))
    result = marks(conn)
    marked = {c for c, (o, _) in result.items() if o}
    assert marked == {10, 40}
    assert (stats.overruled_full, stats.overruled_partial) == (1, 1)
    assert result[10][1] == [
        {
            "citation": "11 Syn. 11",
            "case_name": "Synthetic11 v. Party",
            "cluster_id": 11,
            "form": "active",
            "scope": "full",
            "sentence": "About 10.",
        }
    ]
    assert result[40][1][0]["scope"] == "partial"
    assert all(e == [] for c, (o, e) in result.items() if not o)


def test_retrievable_view_and_mark_cleared(conn, tmp_path):
    insert_other(conn)
    load(
        conn,
        write(
            tmp_path,
            [
                record(10, "gactapp", "2005-01-01"),
                record(11, "ga", "2010-01-01", overrules=[(10, "active", "full")]),
            ],
        ),
    )

    def retrievable():
        return {
            r[0]
            for r in conn.execute(
                "SELECT a.citation FROM retrievable_piece p "
                "JOIN authority a ON a.id = p.authority_id"
            )
        }

    assert "10 Syn. 10" not in retrievable()
    assert {"11 Syn. 11", "O.C.G.A. § 44-7-34", "12 C.F.R. § 1006.1"} <= retrievable()
    load(conn, write(tmp_path, [record(10, "gactapp", "2005-01-01")], "s2"))
    assert marks(conn) == {10: (False, [])}
    assert "10 Syn. 10" in retrievable()


def test_statutes_cannot_be_marked(conn):
    insert_other(conn)
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("UPDATE authority SET overruled = true WHERE kind = 'statute'")


def test_one_authority_per_cluster(conn, tmp_path):
    load(conn, write(tmp_path, [record(1)]))
    with pytest.raises(psycopg.errors.UniqueViolation):
        conn.execute(
            "INSERT INTO authority (kind, jurisdiction, citation, source_url, as_of_date, metadata)"
            " VALUES ('opinion', 'GA', 'other', 'u', '2020-01-01', '{\"cluster_id\": 1}')"
        )


def test_schema_upgrade_keeps_milestone_2_rows(db_conn):
    # A Milestone 2 database: the schema before this milestone, holding a GA Statute.
    from lawyer_bot.db import schema_sql

    m2 = schema_sql().split("-- Milestone 3:")[0]
    db_conn.execute(m2)
    statutes = StatuteSnapshot("GA", "r", date(2022, 11, 1), [ga_section("44-7-34")])
    load_snapshot(db_conn, statutes, embedding_model=MODEL, embedder_factory=FakeEmbedder)
    before = db_conn.execute(
        "SELECT id, kind, citation, metadata, created_at FROM authority"
    ).fetchall()
    pieces = db_conn.execute("SELECT id, text, embedding::text, metadata FROM piece").fetchall()
    apply_schema(db_conn)
    apply_schema(db_conn)
    assert (
        db_conn.execute("SELECT id, kind, citation, metadata, created_at FROM authority").fetchall()
        == before
    )
    assert db_conn.execute("SELECT id, text, embedding::text, metadata FROM piece").fetchall() == (
        pieces
    )
    assert db_conn.execute("SELECT overruled, overruled_evidence FROM authority").fetchall() == [
        (False, [])
    ]
    assert db_conn.execute("SELECT count(*) FROM retrievable_piece").fetchone()[0] == 1
