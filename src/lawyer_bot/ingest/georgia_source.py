"""Georgia Statutes source: the Public.Resource.Org bulk O.C.G.A. on the Internet Archive.

The item holds dated release folders (e.g. `release86.2022.11/`) of per-title files
(`gov.ga.ocga.title.44.odt`). The text is public domain after
Georgia v. Public.Resource.Org (2020).
"""

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from lawyer_bot.ingest.errors import IngestError, InputError
from lawyer_bot.ingest.http import PoliteClient

ITEM = "gov.ga.ocga.2018"
METADATA_URL = f"https://archive.org/metadata/{ITEM}"
DOWNLOAD_BASE = f"https://archive.org/download/{ITEM}/"
MANIFEST_NAME = "manifest.json"

RELEASE_RE = re.compile(r"^release(\d+)\.(\d{4})\.(\d{2})(?:\.(\d{2}))?$")
TITLE_FILE_RE = re.compile(r"^gov\.ga\.ocga\.title\.(\d{2})\.odt$")
MD5_RE = re.compile(r"^[0-9a-f]{32}$")


@dataclass(frozen=True)
class SourceFile:
    """One title ODT in a release."""

    title: str  # without leading zeros, e.g. "9"
    name: str  # file name, e.g. "gov.ga.ocga.title.09.odt"
    md5: str
    size: int | None
    url: str


def release_number(name: str) -> int:
    match = RELEASE_RE.match(name)
    if not match:
        raise InputError(f"not a release name: {name}")
    return int(match.group(1))


def as_of_from_release(name: str) -> date:
    """`release86.2022.11` gives 2022-11-01; `release81.2021.08.17` gives 2021-08-17."""
    match = RELEASE_RE.match(name)
    if not match:
        raise InputError(f"not a release name: {name}")
    year, month, day = match.group(2), match.group(3), match.group(4) or "01"
    try:
        return date(int(year), int(month), int(day))
    except ValueError as exc:
        raise InputError(f"release {name} does not carry a valid date") from exc


def parse_as_of(value: str) -> date:
    """Parse a YYYY-MM-DD As-of Date."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"invalid As-of Date {value!r}: expected YYYY-MM-DD")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid As-of Date {value!r}: expected YYYY-MM-DD") from exc


def discover_releases(metadata: Any) -> dict[str, dict[str, SourceFile]]:
    """Map each release folder that has title ODTs to its files, keyed by title number.

    File names come from the metadata, but only names of the exact form
    `releaseNN.YYYY.MM[.DD]/gov.ga.ocga.title.NN.odt` are accepted, and URLs are always
    built on the fixed archive.org download base.
    """
    files = metadata.get("files") if isinstance(metadata, dict) else None
    if not isinstance(files, list):
        raise IngestError("archive.org metadata has no file list")
    releases: dict[str, dict[str, SourceFile]] = {}
    for entry in files:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            continue
        parts = entry["name"].split("/")
        if len(parts) != 2:
            continue
        folder, name = parts
        title_match = TITLE_FILE_RE.match(name)
        if not RELEASE_RE.match(folder) or not title_match:
            continue
        md5 = str(entry.get("md5", "")).lower()
        if not MD5_RE.match(md5):
            continue
        size = entry.get("size")
        title = str(int(title_match.group(1)))
        releases.setdefault(folder, {})[title] = SourceFile(
            title=title,
            name=name,
            md5=md5,
            size=int(size) if str(size).isdigit() else None,
            url=f"{DOWNLOAD_BASE}{folder}/{name}",
        )
    return releases


def choose_release(releases: dict[str, dict[str, SourceFile]], requested: str | None) -> str:
    """The newest release with title ODTs, or the requested one."""
    if not releases:
        raise IngestError("archive.org metadata lists no release with O.C.G.A. title ODT files")
    if requested is None:
        return max(releases, key=release_number)
    if requested not in releases:
        available = ", ".join(sorted(releases, key=release_number))
        raise InputError(f"unknown release {requested}; available releases: {available}")
    return requested


def files_for_titles(
    release: str, files: dict[str, SourceFile], titles: set[str]
) -> list[SourceFile]:
    missing = sorted(titles - files.keys(), key=int)
    if missing:
        raise IngestError(f"release {release} has no ODT for title(s) {', '.join(missing)}")
    return [files[t] for t in sorted(titles, key=int)]


@dataclass
class DownloadResult:
    release: str
    as_of_date: date
    directory: Path
    downloaded: int
    already_present: int


def download_release(
    client: PoliteClient,
    raw_root: Path,
    titles: set[str],
    *,
    release: str | None = None,
    as_of: date | None = None,
) -> DownloadResult:
    """Download the title ODTs the scope needs and write manifest.json next to them."""
    metadata = client.get_json(METADATA_URL)
    releases = discover_releases(metadata)
    chosen = choose_release(releases, release)
    as_of_date = as_of or as_of_from_release(chosen)
    selected = files_for_titles(chosen, releases[chosen], titles)

    directory = raw_root / chosen
    downloaded = present = 0
    for source in selected:
        if client.download(source.url, directory / source.name, source.md5):
            downloaded += 1
        else:
            present += 1

    manifest = {
        "item": ITEM,
        "metadata_url": METADATA_URL,
        "release": chosen,
        "as_of_date": as_of_date.isoformat(),
        "files": [
            {
                "title": s.title,
                "name": s.name,
                "url": s.url,
                "md5": s.md5,
                "size": s.size,
            }
            for s in selected
        ],
    }
    write_json_atomic(directory / MANIFEST_NAME, manifest)
    return DownloadResult(chosen, as_of_date, directory, downloaded, present)


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_manifest(directory: Path) -> dict[str, Any]:
    path = directory / MANIFEST_NAME
    if not path.is_file():
        raise InputError(
            f"{path} not found; run `python -m lawyer_bot.ingest georgia download` first"
        )
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        files = manifest["files"]
        manifest["as_of_date"] = date.fromisoformat(manifest["as_of_date"])
        if not isinstance(files, list):
            raise TypeError("files is not a list")
    except (ValueError, KeyError, TypeError) as exc:
        raise IngestError(f"{path} is not a valid manifest") from exc
    return manifest


def newest_local_release(root: Path, what: str, hint: str) -> str:
    """The newest release folder under `root` (for build and load without --release)."""
    names = (
        [p.name for p in root.iterdir() if p.is_dir() and RELEASE_RE.match(p.name)]
        if (root.is_dir())
        else []
    )
    if not names:
        raise InputError(f"no {what} release found under {root}; run {hint} first")
    return max(names, key=release_number)
