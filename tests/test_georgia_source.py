"""AC1, AC3, AC4: release discovery, As-of Date and download of the needed titles."""

import json
from datetime import date

import httpx
import pytest

from fixtures.ga_odt import FakeArchive, archive_metadata, odt_bytes, title_9, title_44
from lawyer_bot.ingest.errors import IngestError, InputError
from lawyer_bot.ingest.georgia_source import (
    as_of_from_release,
    choose_release,
    discover_releases,
    download_release,
    parse_as_of,
)
from lawyer_bot.ingest.http import PoliteClient

OLD = "release81.2021.08.17"
NEW = "release86.2022.11"


def releases_fixture():
    t44 = odt_bytes(title_44())
    t09 = odt_bytes(title_9())
    t01 = odt_bytes(["TITLE 1 Synthetic"])
    return {
        OLD: {"gov.ga.ocga.title.09.odt": t09, "gov.ga.ocga.title.44.odt": t44},
        NEW: {
            "gov.ga.ocga.title.01.odt": t01,
            "gov.ga.ocga.title.09.odt": t09,
            "gov.ga.ocga.title.44.odt": t44,
            "gov.ga.ocga.title.44.rtf": b"rtf",
            "gov.ga.ocga.constitution.ga.odt": b"constitution",
        },
        # A folder with no title ODTs is not a usable release.
        "release87.2023.02": {"gov.ga.ocga.title.44.rtf": b"rtf only"},
    }


def client(archive):
    return PoliteClient(transport=archive.transport(), sleep=lambda s: None)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("release86.2022.11", date(2022, 11, 1)),
        ("release81.2021.08.17", date(2021, 8, 17)),
        ("release70.2018.12.01", date(2018, 12, 1)),
    ],
)
def test_as_of_from_release(name, expected):
    assert as_of_from_release(name) == expected


@pytest.mark.parametrize("value", ["2022-13-01", "2022-02-30", "22-11-01", "yesterday", ""])
def test_invalid_as_of_rejected(value):
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        parse_as_of(value)


def test_discovery_only_keeps_title_odts():
    releases = discover_releases(archive_metadata(releases_fixture()))
    assert set(releases) == {OLD, NEW}
    assert set(releases[NEW]) == {"1", "9", "44"}
    source = releases[NEW]["44"]
    assert source.url == (
        "https://archive.org/download/gov.ga.ocga.2018/release86.2022.11/gov.ga.ocga.title.44.odt"
    )


def test_discovery_ignores_unsafe_names():
    metadata = {
        "files": [
            {"name": f"{NEW}/../gov.ga.ocga.title.44.odt", "md5": "a" * 32},
            {"name": f"{NEW}/sub/gov.ga.ocga.title.44.odt", "md5": "a" * 32},
            {"name": f"{NEW}/gov.ga.ocga.title.44.odt", "md5": "not-an-md5"},
        ]
    }
    assert discover_releases(metadata) == {}


def test_newest_release_chosen():
    releases = discover_releases(archive_metadata(releases_fixture()))
    assert choose_release(releases, None) == NEW
    assert choose_release(releases, OLD) == OLD


def test_unknown_release_lists_available():
    releases = discover_releases(archive_metadata(releases_fixture()))
    with pytest.raises(InputError, match=f"unknown release release99.2030.01.*{OLD}, {NEW}"):
        choose_release(releases, "release99.2030.01")


def test_no_odt_release_is_an_error():
    with pytest.raises(IngestError, match="no release"):
        choose_release(discover_releases({"files": []}), None)


def test_download_fetches_only_needed_titles(tmp_path):
    archive = FakeArchive(releases_fixture())
    with client(archive) as c:
        result = download_release(c, tmp_path, {"44", "9"})
    assert result.release == NEW
    assert result.as_of_date == date(2022, 11, 1)
    assert (result.downloaded, result.already_present) == (2, 0)
    assert sorted(p.name for p in (tmp_path / NEW).iterdir()) == [
        "gov.ga.ocga.title.09.odt",
        "gov.ga.ocga.title.44.odt",
        "manifest.json",
    ]
    assert all("title.01" not in url for url in archive.file_requests())

    manifest = json.loads((tmp_path / NEW / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["release"] == NEW
    assert manifest["as_of_date"] == "2022-11-01"
    names = [f["name"] for f in manifest["files"]]
    assert names == ["gov.ga.ocga.title.09.odt", "gov.ga.ocga.title.44.odt"]
    for entry in manifest["files"]:
        assert entry["url"].startswith("https://archive.org/download/gov.ga.ocga.2018/")
        assert len(entry["md5"]) == 32


def test_second_download_skips_good_files(tmp_path):
    archive = FakeArchive(releases_fixture())
    with client(archive) as c:
        download_release(c, tmp_path, {"44"})
        result = download_release(c, tmp_path, {"44"})
    assert (result.downloaded, result.already_present) == (0, 1)
    assert len(archive.file_requests()) == 1


def test_requested_release_and_as_of_override(tmp_path):
    archive = FakeArchive(releases_fixture())
    with client(archive) as c:
        result = download_release(c, tmp_path, {"44"}, release=OLD, as_of=date(2021, 9, 1))
    assert result.release == OLD
    manifest = json.loads((tmp_path / OLD / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["as_of_date"] == "2021-09-01"


def test_missing_title_is_an_error(tmp_path):
    archive = FakeArchive(releases_fixture())
    with client(archive) as c, pytest.raises(IngestError, match="title\\(s\\) 51"):
        download_release(c, tmp_path, {"44", "51"})
    assert not (tmp_path / NEW / "manifest.json").exists()


def test_md5_mismatch_leaves_no_partial_files(tmp_path):
    releases = releases_fixture()
    archive = FakeArchive(
        releases,
        override=lambda r: (
            httpx.Response(200, content=b"tampered")
            if r.url.path.endswith("title.44.odt")
            else None
        ),
    )
    with client(archive) as c, pytest.raises(IngestError, match="md5 mismatch"):
        download_release(c, tmp_path, {"44"})
    leftovers = [p.name for p in tmp_path.rglob("*") if p.is_file()]
    assert leftovers == []
