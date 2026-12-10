"""The Georgia Statutes pipeline: download, build and load one dated snapshot."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import httpx
import psycopg

from lawyer_bot.config import Settings
from lawyer_bot.db import DatabaseError, _safe_reason, connect, describe_target
from lawyer_bot.embedding import Embedder
from lawyer_bot.ingest.errors import IngestError, InputError
from lawyer_bot.ingest.georgia_parse import parse_release
from lawyer_bot.ingest.georgia_source import (
    as_of_from_release,
    download_release,
    newest_local_release,
    read_manifest,
    write_json_atomic,
)
from lawyer_bot.ingest.http import PoliteClient
from lawyer_bot.ingest.load import StatuteSnapshot, load_snapshot
from lawyer_bot.ingest.models import StatuteSection
from lawyer_bot.ingest.scope import Scope, load_scope

JURISDICTION = "GA"
SECTIONS_NAME = "sections.jsonl"
SNAPSHOT_NAME = "snapshot.json"
CLI = "python -m lawyer_bot.ingest georgia"


def raw_root(settings: Settings) -> Path:
    return settings.data_dir / "raw" / "ga"


def processed_root(settings: Settings) -> Path:
    return settings.data_dir / "processed" / "ga"


@dataclass
class Summary:
    """Counts printed at the end of a command, one per line."""

    lines: list[tuple[str, object]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add(self, label: str, value: object) -> None:
        self.lines.append((label, value))


def download(
    settings: Settings,
    summary: Summary,
    *,
    release: str | None,
    as_of: date | None,
    scope: Scope | None = None,
    transport: httpx.BaseTransport | None = None,
    sleep: Callable[[float], None] | None = None,
) -> str:
    scope = scope or load_scope()
    kwargs = {"sleep": sleep} if sleep is not None else {}
    with PoliteClient(transport=transport, **kwargs) as client:
        result = download_release(
            client, raw_root(settings), scope.titles, release=release, as_of=as_of
        )
    summary.add("release", result.release)
    summary.add("As-of Date", result.as_of_date.isoformat())
    summary.add("files downloaded", result.downloaded)
    summary.add("files already present", result.already_present)
    return result.release


def build(
    settings: Settings,
    summary: Summary,
    *,
    release: str | None,
    as_of: date | None,
    scope: Scope | None = None,
) -> str:
    scope = scope or load_scope()
    root = raw_root(settings)
    release = release or newest_local_release(root, "downloaded", f"`{CLI} download`")
    manifest = read_manifest(root / release)
    as_of_date = as_of or manifest["as_of_date"]

    paths: list[Path] = []
    urls: dict[str, str] = {}
    for entry in manifest["files"]:
        path = root / release / entry["name"]
        if not path.is_file():
            raise InputError(f"{path} is missing; run `{CLI} download` again")
        paths.append(path)
        urls[entry["name"]] = entry["url"]

    sections, stats = parse_release(paths)
    for section in sections:
        section.source_url = urls[section.source_file]
    kept, scope_warnings = scope.apply(sections)
    summary.warnings.extend(stats.warnings)
    summary.warnings.extend(scope_warnings)

    out_dir = processed_root(settings) / release
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / SECTIONS_NAME
    tmp = target.with_name(target.name + ".part")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            for section in kept:
                fh.write(json.dumps(section.to_dict(), ensure_ascii=False) + "\n")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    write_json_atomic(
        out_dir / SNAPSHOT_NAME,
        {
            "jurisdiction": JURISDICTION,
            "release": release,
            "as_of_date": as_of_date.isoformat(),
            "sections": len(kept),
        },
    )

    summary.add("release", release)
    summary.add("As-of Date", as_of_date.isoformat())
    summary.add("sections parsed", stats.parsed)
    summary.add("sections in scope", len(kept))
    summary.add("sections skipped (repealed/reserved/empty)", stats.skipped)
    summary.add("duplicate citations", stats.duplicates)
    return release


def read_snapshot(settings: Settings, release: str | None, as_of: date | None) -> StatuteSnapshot:
    root = processed_root(settings)
    hint = f"`{CLI} build`"
    release = release or newest_local_release(root, "built", hint)
    path = root / release / SECTIONS_NAME
    if not path.is_file():
        raise InputError(f"{path} not found; run {hint} first")
    as_of_date = as_of
    if as_of_date is None:
        meta_path = root / release / SNAPSHOT_NAME
        try:
            as_of_date = date.fromisoformat(
                json.loads(meta_path.read_text(encoding="utf-8"))["as_of_date"]
            )
        except (OSError, ValueError, KeyError, TypeError):
            as_of_date = as_of_from_release(release)
    sections: list[StatuteSection] = []
    with path.open(encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                sections.append(StatuteSection.from_dict(json.loads(line)))
            except (ValueError, TypeError) as exc:
                raise IngestError(f"{path.name} line {line_number} is not a valid record") from exc
    return StatuteSnapshot(JURISDICTION, release, as_of_date, sections)


def load(
    settings: Settings,
    summary: Summary,
    *,
    release: str | None,
    as_of: date | None,
    embedder_factory: Callable[[], Embedder],
) -> None:
    snapshot = read_snapshot(settings, release, as_of)
    if not snapshot.sections:
        raise InputError(
            f"the snapshot {snapshot.release} has no in-scope sections; refusing to load it"
        )
    target = describe_target(settings.database_url)
    with connect(settings) as conn:
        conn.autocommit = True
        try:
            stats = load_snapshot(
                conn,
                snapshot,
                embedding_model=settings.embedding_model,
                embedder_factory=embedder_factory,
            )
        except psycopg.Error as exc:
            reason = _safe_reason(exc, settings.database_url)
            raise DatabaseError(f"could not load the snapshot at {target}: {reason}") from exc
    summary.add("release", snapshot.release)
    summary.add("As-of Date", snapshot.as_of_date.isoformat())
    summary.add("Authorities loaded", stats.loaded)
    summary.add("Authorities removed", stats.removed)
    summary.add("embeddings computed", stats.computed)
    summary.add("embeddings reused", stats.reused)
    summary.add("embeddings truncated", stats.truncated)
