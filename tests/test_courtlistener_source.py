"""Milestone 3 AC1, AC3, AC4: listing the bucket and downloading a snapshot."""

import json
from datetime import date

import pytest

from fixtures.courtlistener import FakeBucket, listing_xml, snapshot_files
from lawyer_bot.ingest.courtlistener_source import (
    BUCKET_URL,
    choose_snapshot,
    complete_snapshots,
    download_snapshot,
    list_bucket,
    parse_listing,
)
from lawyer_bot.ingest.errors import IngestError, InputError
from lawyer_bot.ingest.http import PoliteClient

OLD, NEW, NEWER = "2026-06-30", "2026-09-30", "2026-12-31"
KINDS = ("courts", "dockets", "opinion-clusters", "citations", "opinions")


def bucket(**kwargs):
    files = {**snapshot_files(OLD, {}), **snapshot_files(NEW, {})}
    # A newer date with a 14-byte placeholder for opinions, and one missing citations.
    sizes = {f"bulk-data/{k}-{NEWER}.csv.bz2": 5000 for k in KINDS}
    sizes[f"bulk-data/opinions-{NEWER}.csv.bz2"] = 14
    sizes["bulk-data/courts-2027-01-31.csv.bz2"] = 5000
    sizes["bulk-data/../evil-2026-09-30.csv.bz2"] = 5000
    sizes["bulk-data/people-db-schools-2026-09-30.csv.bz2"] = 5000
    return FakeBucket(files, sizes=sizes, **kwargs)


def client(fake):
    return PoliteClient(transport=fake.transport(), sleep=lambda s: None)


def test_newest_complete_snapshot_skips_placeholders():
    snapshots = complete_snapshots(list_bucket(client(bucket())))
    assert sorted(snapshots) == [OLD, NEW]
    assert choose_snapshot(snapshots, None) == NEW
    files = snapshots[NEW]
    assert set(files) == set(KINDS)
    assert files["opinions"].url == f"{BUCKET_URL}bulk-data/opinions-{NEW}.csv.bz2"


def test_listing_follows_continuation_tokens():
    fake = bucket(page_size=3)
    objects = list_bucket(client(fake))
    listings = [r for r in fake.requests if r.url.path == "/"]
    assert len(listings) > 3
    assert len(objects) == len(fake.objects())
    assert listings[1].url.params["continuation-token"] == "tok-3"


def test_parse_listing_without_namespace_and_bad_xml():
    objects, token = parse_listing(listing_xml([("bulk-data/a", 5)], "t1"))
    assert objects == [("bulk-data/a", 5)] and token == "t1"
    with pytest.raises(IngestError, match="not valid XML"):
        parse_listing("<ListBucketResult")


def test_unknown_snapshot_lists_available():
    snapshots = complete_snapshots(list_bucket(client(bucket())))
    with pytest.raises(InputError, match=f"unknown snapshot 2020-01-01.*{OLD}, {NEW}"):
        choose_snapshot(snapshots, "2020-01-01")


def test_download_writes_files_and_manifest(tmp_path):
    fake = bucket()
    result = download_snapshot(client(fake), tmp_path, disk_free=lambda p: 10**12)
    assert (result.snapshot, result.downloaded, result.already_present) == (NEW, 5, 0)
    assert result.as_of_date == date(2026, 9, 30)
    directory = tmp_path / NEW
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["snapshot"] == NEW and manifest["as_of_date"] == NEW
    assert [f["kind"] for f in manifest["files"]] == list(KINDS)
    for entry in manifest["files"]:
        assert (directory / entry["name"]).stat().st_size == entry["size"]
        assert entry["url"] == BUCKET_URL + "bulk-data/" + entry["name"]
    assert sorted(p.name for p in directory.iterdir()) == sorted(
        [f"{k}-{NEW}.csv.bz2" for k in KINDS] + ["manifest.json"]
    )

    again = download_snapshot(client(fake), tmp_path, disk_free=lambda p: 0)
    assert (again.downloaded, again.already_present) == (0, 5)


def test_requested_snapshot_and_as_of_override(tmp_path):
    result = download_snapshot(
        client(bucket()),
        tmp_path,
        snapshot=OLD,
        as_of=date(2026, 7, 4),
        disk_free=lambda p: 10**12,
    )
    assert result.snapshot == OLD and result.as_of_date == date(2026, 7, 4)


def test_disk_space_refusal_names_needed_and_free(tmp_path):
    fake = bucket()
    with pytest.raises(InputError, match=r"needs 0\.0 GB, but only 0\.0 GB is free"):
        download_snapshot(client(fake), tmp_path, disk_free=lambda p: 100)
    assert fake.file_requests() == []


def test_disk_space_counts_only_missing_bytes(tmp_path):
    fake = bucket()
    download_snapshot(client(fake), tmp_path, disk_free=lambda p: 10**12)
    sizes = {k: s for k, s in fake.objects()}
    opinions = tmp_path / NEW / f"opinions-{NEW}.csv.bz2"
    data = opinions.read_bytes()
    opinions.unlink()
    (tmp_path / NEW / f"opinions-{NEW}.csv.bz2.part").write_bytes(data[:1000])
    remaining = sizes[f"bulk-data/opinions-{NEW}.csv.bz2"] - 1000
    with pytest.raises(InputError):
        download_snapshot(client(fake), tmp_path, disk_free=lambda p: remaining - 1)
    result = download_snapshot(client(fake), tmp_path, disk_free=lambda p: remaining)
    assert result.downloaded == 1
    assert opinions.read_bytes() == data
