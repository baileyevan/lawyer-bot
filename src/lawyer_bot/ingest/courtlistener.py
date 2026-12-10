"""The CourtListener Opinions pipeline: download, build and load one bulk snapshot."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TextIO

import httpx
import psycopg

from lawyer_bot.config import Settings
from lawyer_bot.db import DatabaseError, _safe_reason, connect, describe_target
from lawyer_bot.embedding import Embedder
from lawyer_bot.ingest.courtlistener_source import (
    download_snapshot,
    free_bytes,
    newest_local_snapshot,
    read_manifest,
    write_json_atomic,
)
from lawyer_bot.ingest.errors import IngestError, InputError
from lawyer_bot.ingest.http import PoliteClient
from lawyer_bot.ingest.opinion_config import SelectionConfig, load_selection
from lawyer_bot.ingest.opinion_load import load_opinions
from lawyer_bot.ingest.opinion_select import OPINIONS_NAME, Progress, select_opinions
from lawyer_bot.ingest.statute_cites import StatuteCitationFinder
from lawyer_bot.ingest.summary import Summary

SNAPSHOT_NAME = "snapshot.json"
CLI = "python -m lawyer_bot.ingest opinions"


@dataclass(frozen=True)
class CorpusStatute:
    jurisdiction: str
    citation: str
    practice_areas: tuple[str, ...]


def raw_root(settings: Settings) -> Path:
    return settings.data_dir / "raw" / "courtlistener"


def processed_root(settings: Settings) -> Path:
    return settings.data_dir / "processed" / "courtlistener"


def corpus_statutes(settings: Settings) -> list[CorpusStatute]:
    """The Statutes in the Corpus (rule (a) reads them; nothing is written)."""
    target = describe_target(settings.database_url)
    with connect(settings) as conn:
        try:
            rows = conn.execute(
                "SELECT jurisdiction, citation, metadata->'practice_areas' "
                "FROM authority WHERE kind = 'statute' ORDER BY jurisdiction, citation"
            ).fetchall()
        except psycopg.Error as exc:
            reason = _safe_reason(exc, settings.database_url)
            raise DatabaseError(f"could not read the Statutes at {target}: {reason}") from exc
    return [
        CorpusStatute(j, c, tuple(a for a in (areas or []) if isinstance(a, str)))
        for j, c, areas in rows
    ]


def download(
    settings: Settings,
    summary: Summary,
    *,
    snapshot: str | None,
    as_of: date | None,
    transport: httpx.BaseTransport | None = None,
    sleep: Callable[[float], None] | None = None,
    disk_free: Callable[[Path], int] = free_bytes,
) -> str:
    kwargs = {"sleep": sleep} if sleep is not None else {}
    with PoliteClient(transport=transport, **kwargs) as client:
        result = download_snapshot(
            client, raw_root(settings), snapshot=snapshot, as_of=as_of, disk_free=disk_free
        )
    summary.add("snapshot", result.snapshot)
    summary.add("As-of Date", result.as_of_date.isoformat())
    summary.add("files downloaded", result.downloaded)
    summary.add("files already present", result.already_present)
    return result.snapshot


def build(
    settings: Settings,
    summary: Summary,
    *,
    snapshot: str | None,
    as_of: date | None,
    config: SelectionConfig | None = None,
    statutes_loader: Callable[[Settings], list[CorpusStatute]] = corpus_statutes,
    progress_stream: TextIO | None = None,
) -> str:
    config = config or load_selection()
    root = raw_root(settings)
    hint = f"`{CLI} download`"
    snapshot = snapshot or newest_local_snapshot(root, "downloaded", hint)
    manifest = read_manifest(root / snapshot, hint)
    as_of_date = as_of or manifest["as_of_date"]

    statutes = statutes_loader(settings)
    finder = StatuteCitationFinder((s.jurisdiction, s.citation) for s in statutes)
    statute_areas = {s.citation: list(s.practice_areas) for s in statutes}
    out_dir = processed_root(settings) / snapshot
    stats = select_opinions(
        manifest["paths"],
        out_dir,
        config=config,
        finder=finder,
        statute_areas=statute_areas,
        progress=Progress(progress_stream),
    )
    summary.warnings.extend(stats.warnings)
    counts = {
        "clusters_read": stats.clusters_read,
        "clusters_kept": stats.clusters_kept,
        "matched_rule_a": stats.matched_a,
        "matched_rule_b": stats.matched_b,
        "selected_rule_a": stats.selected_a,
        "selected_rule_b": stats.selected_b,
        "selected": stats.selected,
        "skipped_short": stats.skipped_short,
        "skipped_no_controlling_opinion": stats.skipped_no_controlling,
        "skipped_unparsable_rows": stats.skipped_unparsable,
        "duplicate_citations": stats.duplicate_citations,
    }
    write_json_atomic(
        out_dir / SNAPSHOT_NAME,
        {
            "source": "CourtListener bulk data (Free Law Project)",
            "snapshot": snapshot,
            "as_of_date": as_of_date.isoformat(),
            "corpus_statutes_used": stats.statutes_used,
            "max_piece_chars": config.max_piece_chars,
            "counts": counts,
        },
    )
    summary.add("snapshot", snapshot)
    summary.add("As-of Date", as_of_date.isoformat())
    summary.add("Corpus Statutes used for rule (a)", stats.statutes_used)
    summary.add("clusters read", stats.clusters_read)
    summary.add("clusters kept", stats.clusters_kept)
    summary.add("Opinions matching rule (a)", stats.matched_a)
    summary.add("Opinions matching rule (b)", stats.matched_b)
    summary.add("Opinions selected by rule (a)", stats.selected_a)
    summary.add("Opinions selected by rule (b)", stats.selected_b)
    summary.add("Opinions selected", stats.selected)
    summary.add("Opinions skipped (short text)", stats.skipped_short)
    summary.add("clusters skipped (no controlling Opinion)", stats.skipped_no_controlling)
    summary.add("rows skipped (unparsable)", stats.skipped_unparsable)
    summary.add("duplicate citations", stats.duplicate_citations)
    return snapshot


def _read_snapshot_meta(directory: Path, hint: str) -> dict:
    path = directory / SNAPSHOT_NAME
    if not path.is_file():
        raise InputError(f"{path} not found; run {hint} first")
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["as_of_date"] = date.fromisoformat(meta["as_of_date"])
        if not isinstance(meta["max_piece_chars"], int) or meta["max_piece_chars"] < 1:
            raise ValueError("max_piece_chars")
    except (ValueError, KeyError, TypeError) as exc:
        raise IngestError(f"{path} is not a valid snapshot file") from exc
    return meta


def load(
    settings: Settings,
    summary: Summary,
    *,
    snapshot: str | None,
    as_of: date | None,
    embedder_factory: Callable[[], Embedder],
) -> None:
    root = processed_root(settings)
    hint = f"`{CLI} build`"
    snapshot = snapshot or newest_local_snapshot(root, "built", hint)
    directory = root / snapshot
    records = directory / OPINIONS_NAME
    if not records.is_file():
        raise InputError(f"{records} not found; run {hint} first")
    meta = _read_snapshot_meta(directory, hint)
    as_of_date = as_of or meta["as_of_date"]
    target = describe_target(settings.database_url)
    with connect(settings) as conn:
        conn.autocommit = True
        try:
            stats = load_opinions(
                conn,
                records,
                snapshot=snapshot,
                as_of_date=as_of_date,
                max_piece_chars=meta["max_piece_chars"],
                cache_dir=directory,
                embedding_model=settings.embedding_model,
                embedder_factory=embedder_factory,
            )
        except psycopg.Error as exc:
            reason = _safe_reason(exc, settings.database_url)
            raise DatabaseError(f"could not load the snapshot at {target}: {reason}") from exc
    summary.add("snapshot", snapshot)
    summary.add("As-of Date", as_of_date.isoformat())
    summary.add("Authorities loaded", stats.loaded)
    summary.add("Authorities removed", stats.removed)
    summary.add("pieces", stats.pieces)
    summary.add("embeddings computed", stats.computed)
    summary.add("embeddings reused", stats.reused)
    summary.add("embeddings truncated", stats.truncated)
    summary.add("Opinions marked overruled (full)", stats.overruled_full)
    summary.add("Opinions marked overruled (partial)", stats.overruled_partial)
