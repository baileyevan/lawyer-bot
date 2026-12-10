"""Select Opinions from one CourtListener bulk snapshot (R10, ADR 0002) and write
`opinions.jsonl` for the load step.

The passes stream the bz2 CSVs once each:
  1. courts: names and citation strings of the configured courts
  2. dockets: docket id -> court, for the configured courts only
  3. clusters: kept when published, not blocked, not criminal, from a configured court
  4. opinions: controlling types of kept clusters; those matching rule (a) or (b) are
     written with their paragraphs to a gzip work file, so the large file is read once
  5. ranking with the caps, then citations for the selected clusters only
Then the selected Opinions are written to `opinions.jsonl`.
"""

import gzip
import json
import re
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from lawyer_bot.ingest.bulk_csv import ReadStats, iter_rows, parse_bool, parse_int
from lawyer_bot.ingest.opinion_config import SelectionConfig
from lawyer_bot.ingest.opinion_text import (
    CONTROLLING_TYPES,
    TEXT_FIELDS,
    opinion_paragraphs,
    overrule_statements,
)
from lawyer_bot.ingest.scope import PRACTICE_AREAS
from lawyer_bot.ingest.statute_cites import StatuteCitationFinder

OPINIONS_NAME = "opinions.jsonl"
WORK_NAME = "matched-opinions.jsonl.gz"
SOURCE_URL = "https://www.courtlistener.com/opinion/{cluster_id}/{slug}/"
SLUG_RE = re.compile(r"[^a-z0-9-]+")
PROGRESS_SECONDS = 30.0

# CourtListener citation types, in order of preference (AC13). WL and LEXIS come last.
FEDERAL, STATE, STATE_REGIONAL, SPECIALTY, SCOTUS_EARLY, LEXIS, WEST, NEUTRAL = range(1, 9)
CITATION_PREFERENCE = {STATE: 0, STATE_REGIONAL: 1, FEDERAL: 2, NEUTRAL: 3, WEST: 9, LEXIS: 9}
OTHER_PREFERENCE = 4


class Progress:
    """Prints a progress line to stderr at most every `interval` seconds."""

    def __init__(
        self,
        stream: TextIO | None = None,
        clock: Callable[[], float] = time.monotonic,
        interval: float = PROGRESS_SECONDS,
    ) -> None:
        self.stream = stream
        self.clock = clock
        self.interval = interval
        self._last = clock()

    def tick(self, label: str, rows: int) -> None:
        now = self.clock()
        if now - self._last >= self.interval:
            self._last = now
            print(f"progress: {label}: {rows:,} rows read", file=self.stream or sys.stderr)


@dataclass(slots=True)
class Cluster:
    id: int
    court_id: str
    case_name: str
    date_filed: str
    citation_count: int
    slug: str
    docket_number: str
    statutes: set[str] = field(default_factory=set)
    keywords: dict[str, int] = field(default_factory=dict)

    def rank_key(self) -> tuple[int, str, int]:
        # Most-cited first; ties go to the newer Opinion, then the lower id.
        return (-self.citation_count, _invert(self.date_filed), self.id)


def _invert(day: str) -> str:
    """A string that sorts newer dates first (an unknown date sorts last)."""
    if not day:
        return "\x7f"
    return "".join(chr(0x7F - ord(c)) for c in day)


@dataclass
class BuildStats:
    clusters_read: int = 0
    clusters_kept: int = 0
    controlling_opinions: int = 0
    skipped_short: int = 0
    skipped_no_controlling: int = 0
    skipped_unparsable: int = 0
    matched_a: int = 0
    matched_b: int = 0
    selected_a: int = 0
    selected_b: int = 0
    selected: int = 0
    duplicate_citations: int = 0
    statutes_used: int = 0
    warnings: list[str] = field(default_factory=list)


def _case_name(row: dict[str, str]) -> str:
    for key in ("case_name", "case_name_short", "case_name_full"):
        name = " ".join(row.get(key, "").split())
        if name:
            return name
    return ""


def citation_sort_key(cite: dict[str, Any]) -> tuple[int, int, str, str]:
    reporter = cite["reporter"]
    preference = CITATION_PREFERENCE.get(cite["type"], OTHER_PREFERENCE)
    if reporter.upper() == "WL" or "LEXIS" in reporter.upper():
        preference = 9
    volume = parse_int(cite["volume"])
    return (preference, volume if volume is not None else 0, reporter, cite["page"])


def format_citation(cite: dict[str, Any]) -> str:
    return f"{cite['volume']} {cite['reporter']} {cite['page']}"


def safe_slug(slug: str) -> str:
    cleaned = SLUG_RE.sub("-", slug.lower()).strip("-")
    return cleaned[:200] or "opinion"


class _Reader:
    def __init__(self, paths: dict[str, Path], stats: BuildStats, progress: Progress) -> None:
        self.paths = paths
        self.stats = stats
        self.progress = progress

    def rows(self, kind: str, columns: list[str]):
        read = ReadStats()
        try:
            for row in iter_rows(self.paths[kind], columns, read):
                self.progress.tick(kind, read.rows)
                yield row
        finally:
            self.stats.skipped_unparsable += read.bad_rows


def select_opinions(
    paths: dict[str, Path],
    out_dir: Path,
    *,
    config: SelectionConfig,
    finder: StatuteCitationFinder,
    statute_areas: dict[str, list[str]] | None = None,
    progress: Progress | None = None,
) -> BuildStats:
    """Run the passes and write `<out_dir>/opinions.jsonl`. Returns the counts."""
    stats = BuildStats(statutes_used=finder.statutes_used)
    stats.warnings.extend(finder.warnings)
    reader = _Reader(paths, stats, progress or Progress())
    courts = config.courts

    # 1. courts
    court_info: dict[str, tuple[str, str]] = {}
    for row in reader.rows("courts", ["id", "full_name", "citation_string"]):
        if row["id"] in courts:
            court_info[row["id"]] = (row["full_name"].strip(), row["citation_string"].strip())
    for court_id in courts:
        if court_id not in court_info:
            stats.warnings.append(f"court {court_id} is not in the courts file")
            court_info[court_id] = (court_id, court_id)

    # 2. dockets
    dockets: dict[int, tuple[str, str]] = {}
    for row in reader.rows("dockets", ["id", "court_id", "docket_number"]):
        if row["court_id"] in courts:
            docket_id = parse_int(row["id"])
            if docket_id is not None:
                dockets[docket_id] = (courts[row["court_id"]].id, row["docket_number"][:200])

    # 3. clusters
    clusters: dict[int, Cluster] = {}
    cluster_columns = [
        "id",
        "docket_id",
        "case_name",
        "case_name_short",
        "case_name_full",
        "slug",
        "date_filed",
        "citation_count",
        "precedential_status",
        "blocked",
    ]
    for row in reader.rows("opinion-clusters", cluster_columns):
        stats.clusters_read += 1
        cluster_id, docket_id = parse_int(row["id"]), parse_int(row["docket_id"])
        if cluster_id is None or docket_id not in dockets:
            continue
        if row["precedential_status"].strip() != "Published" or parse_bool(row["blocked"]):
            continue
        name = _case_name(row)
        if not name or config.is_criminal(name):
            continue
        court_id, docket_number = dockets[docket_id]
        clusters[cluster_id] = Cluster(
            id=cluster_id,
            court_id=court_id,
            case_name=name,
            date_filed=row["date_filed"].strip()[:10],
            citation_count=parse_int(row["citation_count"]) or 0,
            slug=row["slug"],
            docket_number=docket_number.strip(),
        )
    del dockets
    stats.clusters_kept = len(clusters)

    # 4. opinions -> work file
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"
    work_dir.mkdir(exist_ok=True)
    work = work_dir / WORK_NAME
    work_part = work.with_name(work.name + ".part")
    with_controlling: set[int] = set()
    try:
        with gzip.open(work_part, "wt", encoding="utf-8", newline="\n") as fh:
            for row in reader.rows("opinions", ["id", "cluster_id", "type", *TEXT_FIELDS]):
                cluster_id = parse_int(row["cluster_id"])
                cluster = clusters.get(cluster_id) if cluster_id is not None else None
                if cluster is None or row["type"].strip() not in CONTROLLING_TYPES:
                    continue
                with_controlling.add(cluster.id)
                stats.controlling_opinions += 1
                _, paragraphs = opinion_paragraphs(row)
                text = "\n\n".join(paragraphs)
                if len(text) < config.min_text_chars:
                    stats.skipped_short += 1
                    continue
                statutes = finder.find(text)
                keywords = {}
                for keyword in config.keywords:
                    states = courts[cluster.court_id].covered_states
                    if not set(keyword.states) & set(states):
                        continue
                    count = keyword.count(text)
                    if count >= config.min_mentions:
                        keywords[keyword.phrase] = count
                if not statutes and not keywords:
                    continue
                record = {
                    "cluster_id": cluster.id,
                    "opinion_id": parse_int(row["id"]),
                    "type": row["type"].strip(),
                    "paragraphs": paragraphs,
                    "statutes": sorted(statutes),
                    "keywords": keywords,
                    "overrules": [
                        s.to_dict()
                        for s in overrule_statements(row["html_with_citations"], cluster.id)
                    ],
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                cluster.statutes.update(statutes)
                for phrase, count in keywords.items():
                    cluster.keywords[phrase] = cluster.keywords.get(phrase, 0) + count
        work_part.replace(work)
    finally:
        work_part.unlink(missing_ok=True)
    stats.skipped_no_controlling = len(clusters.keys() - with_controlling)

    # 5. ranking
    selected_by = _rank(clusters, config, stats)
    selected = {cid: clusters[cid] for cid in selected_by}
    citations = _citations(reader, selected)
    chosen = _choose_citations(selected, citations, court_info, stats)
    areas = {
        cid: _practice_areas(item.cluster, config, statute_areas or {})
        for cid, item in chosen.items()
    }
    _write_output(work, out_dir / OPINIONS_NAME, chosen, selected_by, areas, config, court_info)
    work.unlink(missing_ok=True)
    stats.selected = len(chosen)
    return stats


def _rank(
    clusters: dict[int, Cluster], config: SelectionConfig, stats: BuildStats
) -> dict[int, list[dict[str, Any]]]:
    by_statute: dict[str, list[Cluster]] = defaultdict(list)
    by_keyword: dict[tuple[str, str], list[Cluster]] = defaultdict(list)
    matched_a: set[int] = set()
    matched_b: set[int] = set()
    for cluster in clusters.values():
        for statute in cluster.statutes:
            by_statute[statute].append(cluster)
            matched_a.add(cluster.id)
        states = config.courts[cluster.court_id].covered_states
        for keyword in config.keywords:
            if cluster.keywords.get(keyword.phrase, 0) < config.min_mentions:
                continue
            for state in keyword.states:
                if state in states:
                    by_keyword[(keyword.phrase, state)].append(cluster)
                    matched_b.add(cluster.id)
    stats.matched_a, stats.matched_b = len(matched_a), len(matched_b)

    reasons: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for statute in sorted(by_statute):
        ranked = sorted(by_statute[statute], key=Cluster.rank_key)[: config.per_statute_limit]
        for rank, cluster in enumerate(ranked, start=1):
            reasons[cluster.id].append({"rule": "a", "statute": statute, "rank": rank})
    selected_a = set(reasons)
    order = {k.phrase: i for i, k in enumerate(config.keywords)}
    for phrase, state in sorted(by_keyword, key=lambda k: (order[k[0]], k[1])):
        ranked = sorted(by_keyword[(phrase, state)], key=Cluster.rank_key)
        for rank, cluster in enumerate(ranked[: config.per_keyword_limit], start=1):
            reasons[cluster.id].append(
                {"rule": "b", "keyword": phrase, "state": state, "rank": rank}
            )
    stats.selected_a = len(selected_a)
    stats.selected_b = sum(1 for r in reasons.values() if any(x["rule"] == "b" for x in r))
    return dict(reasons)


def _citations(reader: _Reader, selected: dict[int, Cluster]) -> dict[int, list[dict]]:
    found: dict[int, list[dict]] = defaultdict(list)
    for row in reader.rows("citations", ["volume", "reporter", "page", "type", "cluster_id"]):
        cluster_id = parse_int(row["cluster_id"])
        if cluster_id not in selected:
            continue
        volume, reporter, page = (" ".join(row[k].split()) for k in ("volume", "reporter", "page"))
        if not (volume and reporter and page):
            continue
        found[cluster_id].append(
            {"volume": volume, "reporter": reporter, "page": page, "type": parse_int(row["type"])}
        )
    return found


@dataclass
class _Chosen:
    cluster: Cluster
    citation: str
    citations: list[str]


def _choose_citations(
    selected: dict[int, Cluster],
    citations: dict[int, list[dict]],
    court_info: dict[str, tuple[str, str]],
    stats: BuildStats,
) -> dict[int, _Chosen]:
    chosen: dict[int, _Chosen] = {}
    for cluster in selected.values():
        cites = sorted(citations.get(cluster.id, []), key=citation_sort_key)
        formatted = list(dict.fromkeys(format_citation(c) for c in cites))
        if formatted:
            citation = formatted[0]
        elif cluster.docket_number:
            court_citation = court_info[cluster.court_id][1]
            citation = f"{cluster.docket_number} ({court_citation} {cluster.date_filed})"
        else:
            citation = f"CourtListener cluster {cluster.id}"
        chosen[cluster.id] = _Chosen(cluster, citation, formatted)

    by_citation: dict[str, list[_Chosen]] = defaultdict(list)
    for item in chosen.values():
        by_citation[item.citation].append(item)
    for citation, items in sorted(by_citation.items()):
        if len(items) < 2:
            continue
        items.sort(key=lambda item: item.cluster.rank_key())
        for dropped in items[1:]:
            del chosen[dropped.cluster.id]
            stats.duplicate_citations += 1
        stats.warnings.append(
            f"duplicate citation {citation}: kept cluster {items[0].cluster.id}, dropped "
            + ", ".join(str(i.cluster.id) for i in items[1:])
        )
    return chosen


def _practice_areas(
    cluster: Cluster, config: SelectionConfig, areas_of: dict[str, list[str]]
) -> list[str]:
    """The cited Corpus Statutes' Practice Areas and the matched keywords' areas."""
    areas: set[str] = set()
    for statute in cluster.statutes:
        areas.update(areas_of.get(statute, []))
    for keyword in config.keywords:
        if cluster.keywords.get(keyword.phrase, 0) >= config.min_mentions:
            areas.add(keyword.practice_area)
    return [a for a in PRACTICE_AREAS if a in areas]


def _write_output(
    work: Path,
    target: Path,
    chosen: dict[int, _Chosen],
    selected_by: dict[int, list[dict[str, Any]]],
    areas: dict[int, list[str]],
    config: SelectionConfig,
    court_info: dict[str, tuple[str, str]],
) -> None:
    """Merge the work file's Opinions per selected cluster and write opinions.jsonl."""
    pending: dict[int, list[dict]] = defaultdict(list)
    remaining: dict[int, int] = defaultdict(int)
    with gzip.open(work, "rt", encoding="utf-8") as fh:
        for line in fh:
            cluster_id = json.loads(line)["cluster_id"]
            if cluster_id in chosen:
                remaining[cluster_id] += 1

    part = target.with_name(target.name + ".part")
    try:
        with (
            gzip.open(work, "rt", encoding="utf-8") as fh,
            part.open("w", encoding="utf-8", newline="\n") as out,
        ):
            for line in fh:
                record = json.loads(line)
                cluster_id = record["cluster_id"]
                if cluster_id not in chosen:
                    continue
                pending[cluster_id].append(record)
                if len(pending[cluster_id]) < remaining[cluster_id]:
                    continue
                parts = sorted(pending.pop(cluster_id), key=lambda r: (r["type"], r["opinion_id"]))
                item = chosen[cluster_id]
                out.write(
                    json.dumps(
                        _output_record(
                            item,
                            parts,
                            selected_by[cluster_id],
                            areas[cluster_id],
                            config,
                            court_info,
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


def _output_record(
    item: _Chosen,
    parts: list[dict],
    reasons: list[dict[str, Any]],
    practice_areas: list[str],
    config: SelectionConfig,
    court_info: dict[str, tuple[str, str]],
) -> dict[str, Any]:
    cluster = item.cluster
    court = config.courts[cluster.court_id]
    court_name, court_citation = court_info[cluster.court_id]
    year = int(cluster.date_filed[:4]) if cluster.date_filed[:4].isdigit() else None
    overrules: list[dict] = []
    for part in parts:
        overrules.extend(part["overrules"])
    return {
        "cluster_id": cluster.id,
        "case_name": cluster.case_name,
        "court_id": court.id,
        "court_name": court_name,
        "court_citation": court_citation,
        "court_level": court.level,
        "jurisdiction": court.jurisdiction,
        "covered_states": list(court.covered_states),
        "date_filed": cluster.date_filed,
        "year": year,
        "citation": item.citation,
        "citations": item.citations,
        "citation_count": cluster.citation_count,
        "docket_number": cluster.docket_number,
        "source_url": SOURCE_URL.format(cluster_id=cluster.id, slug=safe_slug(cluster.slug)),
        "statutes": sorted(cluster.statutes),
        "keywords": dict(sorted(cluster.keywords.items())),
        "practice_areas": practice_areas,
        "selected_by": reasons,
        "opinions": [
            {"opinion_id": p["opinion_id"], "type": p["type"], "paragraphs": p["paragraphs"]}
            for p in parts
        ],
        "overrules": overrules,
    }
