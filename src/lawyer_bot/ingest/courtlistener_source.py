"""CourtListener bulk data: the quarterly CSV snapshots on Free Law Project's public S3.

The bucket is listed with S3 ListObjectsV2 (no account or token). A snapshot date D is
complete when the five files the build needs exist for D, each larger than 1 KB (some
old dates hold 14-byte placeholders). Every download costs Free Law Project egress
fees, so files are fetched once and resumed rather than restarted.
"""

import json
import re
import shutil
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from lawyer_bot.ingest.errors import IngestError, InputError
from lawyer_bot.ingest.http import COURTLISTENER_S3_HOST, PoliteClient

BUCKET_URL = f"https://{COURTLISTENER_S3_HOST}/"
PREFIX = "bulk-data/"
KINDS = ("courts", "dockets", "opinion-clusters", "citations", "opinions")
KEY_RE = re.compile(
    r"^bulk-data/(courts|dockets|opinion-clusters|citations|opinions)-"
    r"(\d{4}-\d{2}-\d{2})\.csv\.bz2$"
)
MIN_FILE_BYTES = 1024
MAX_LIST_PAGES = 1000
MANIFEST_NAME = "manifest.json"
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
GB = 1024**3


@dataclass(frozen=True)
class BulkFile:
    kind: str  # one of KINDS
    name: str  # base name, e.g. "opinions-2026-09-30.csv.bz2"
    url: str
    size: int


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_listing(xml_text: str) -> tuple[list[tuple[str, int]], str | None]:
    """One ListObjectsV2 page: its (key, size) pairs and the next continuation token."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise IngestError("the CourtListener bucket listing is not valid XML") from exc
    objects: list[tuple[str, int]] = []
    truncated = False
    token: str | None = None
    for child in root:
        name = _local(child.tag)
        if name == "Contents":
            fields = {_local(c.tag): (c.text or "").strip() for c in child}
            key, size = fields.get("Key", ""), fields.get("Size", "")
            if key and size.isdigit():
                objects.append((key, int(size)))
        elif name == "IsTruncated":
            truncated = (child.text or "").strip().lower() == "true"
        elif name == "NextContinuationToken":
            token = (child.text or "").strip() or None
    return objects, token if truncated else None


def list_bucket(client: PoliteClient) -> list[tuple[str, int]]:
    """Every (key, size) under bulk-data/, following continuation tokens."""
    objects: list[tuple[str, int]] = []
    token: str | None = None
    seen: set[str] = set()
    for _ in range(MAX_LIST_PAGES):
        params = {"list-type": "2", "prefix": PREFIX}
        if token:
            params["continuation-token"] = token
        page, token = parse_listing(client.get_text(f"{BUCKET_URL}?{urlencode(params)}"))
        objects.extend(page)
        if token is None:
            return objects
        if token in seen:
            raise IngestError("the CourtListener bucket listing repeats a continuation token")
        seen.add(token)
    raise IngestError(f"the CourtListener bucket listing has more than {MAX_LIST_PAGES} pages")


def complete_snapshots(objects: list[tuple[str, int]]) -> dict[str, dict[str, BulkFile]]:
    """Map each complete snapshot date to its five files, keyed by kind.

    Only keys of the exact form `bulk-data/<kind>-YYYY-MM-DD.csv.bz2` are accepted, and
    URLs are always built on the fixed bucket URL.
    """
    by_date: dict[str, dict[str, BulkFile]] = {}
    for key, size in objects:
        match = KEY_RE.match(key)
        if not match or size <= MIN_FILE_BYTES:
            continue
        kind, day = match.groups()
        name = key.removeprefix(PREFIX)
        by_date.setdefault(day, {})[kind] = BulkFile(kind, name, BUCKET_URL + key, size)
    return {day: files for day, files in by_date.items() if set(files) == set(KINDS)}


def choose_snapshot(snapshots: dict[str, dict[str, BulkFile]], requested: str | None) -> str:
    if not snapshots:
        raise IngestError("the CourtListener bucket lists no complete bulk-data snapshot")
    if requested is None:
        return max(snapshots)
    if requested not in snapshots:
        available = ", ".join(sorted(snapshots))
        raise InputError(f"unknown snapshot {requested}; available snapshots: {available}")
    return requested


def parse_snapshot_date(value: str) -> str:
    """Validate a YYYY-MM-DD snapshot date and return it unchanged."""
    if not DATE_RE.match(value):
        raise ValueError(f"invalid snapshot {value!r}: expected YYYY-MM-DD")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid snapshot {value!r}: expected YYYY-MM-DD") from exc
    return value


def bytes_needed(directory: Path, files: list[BulkFile]) -> int:
    """Bytes still to download: complete files count zero, `.part` files their rest."""
    needed = 0
    for f in files:
        dest = directory / f.name
        if dest.is_file() and dest.stat().st_size == f.size:
            continue
        part = dest.with_name(dest.name + ".part")
        have = part.stat().st_size if part.is_file() else 0
        needed += f.size - have if have <= f.size else f.size
    return needed


def free_bytes(path: Path) -> int:
    """Free disk space on the volume of `path` (or of its nearest existing parent)."""
    probe = path.resolve()
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def check_disk_space(needed: int, free: int) -> None:
    if needed > free:
        raise InputError(
            f"not enough free disk space under DATA_DIR: the download needs "
            f"{needed / GB:.1f} GB, but only {free / GB:.1f} GB is free"
        )


@dataclass
class DownloadResult:
    snapshot: str
    as_of_date: date
    directory: Path
    downloaded: int
    already_present: int


def download_snapshot(
    client: PoliteClient,
    raw_root: Path,
    *,
    snapshot: str | None = None,
    as_of: date | None = None,
    disk_free: Callable[[Path], int] = free_bytes,
) -> DownloadResult:
    """Download the five files of one snapshot and write manifest.json next to them."""
    snapshots = complete_snapshots(list_bucket(client))
    chosen = choose_snapshot(snapshots, snapshot)
    files = [snapshots[chosen][kind] for kind in KINDS]
    directory = raw_root / chosen
    check_disk_space(bytes_needed(directory, files), disk_free(raw_root))
    as_of_date = as_of or date.fromisoformat(chosen)

    downloaded = present = 0
    for f in files:
        if client.download_sized(f.url, directory / f.name, f.size):
            downloaded += 1
        else:
            present += 1
    write_json_atomic(
        directory / MANIFEST_NAME,
        {
            "source": "CourtListener bulk data (Free Law Project)",
            "bucket": BUCKET_URL,
            "snapshot": chosen,
            "as_of_date": as_of_date.isoformat(),
            "files": [
                {"kind": f.kind, "name": f.name, "url": f.url, "size": f.size} for f in files
            ],
        },
    )
    return DownloadResult(chosen, as_of_date, directory, downloaded, present)


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_manifest(directory: Path, hint: str) -> dict[str, Any]:
    """The manifest of a downloaded snapshot, with `paths` mapping kind to local file."""
    path = directory / MANIFEST_NAME
    if not path.is_file():
        raise InputError(f"{path} not found; run {hint} first")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["as_of_date"] = date.fromisoformat(manifest["as_of_date"])
        paths: dict[str, Path] = {}
        for entry in manifest["files"]:
            kind, name = entry["kind"], entry["name"]
            if kind not in KINDS or not KEY_RE.match(PREFIX + name):
                raise ValueError(f"unexpected file {name!r}")
            paths[kind] = directory / name
        if set(paths) != set(KINDS):
            raise ValueError("files missing from the manifest")
    except (ValueError, KeyError, TypeError) as exc:
        raise IngestError(f"{path} is not a valid manifest") from exc
    for file_path in paths.values():
        if not file_path.is_file():
            raise InputError(f"{file_path} is missing; run {hint} again")
    manifest["paths"] = paths
    return manifest


def newest_local_snapshot(root: Path, what: str, hint: str) -> str:
    """The newest YYYY-MM-DD folder under `root` (for build and load without --snapshot)."""
    names = (
        [p.name for p in root.iterdir() if p.is_dir() and DATE_RE.match(p.name)]
        if (root.is_dir())
        else []
    )
    if not names:
        raise InputError(f"no {what} snapshot found under {root}; run {hint} first")
    return max(names)
