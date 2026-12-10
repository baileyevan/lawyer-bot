"""Milestone 3 AC6: streaming the COPY-format bz2 CSVs."""

import bz2

import pytest

from fixtures.courtlistener import bz2_csv
from lawyer_bot.ingest.bulk_csv import ReadStats, iter_rows
from lawyer_bot.ingest.errors import IngestError


def write(tmp_path, data, name="opinions-2026-09-30.csv.bz2"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_copy_dialect_quotes_backslashes_newlines_and_nulls(tmp_path):
    rows = [
        {
            "id": 1,
            "cluster_id": 2,
            "type": "010combined",
            "plain_text": 'He said "stop".\nA back\\slash, a comma.\n\nNew paragraph.',
        },
        {"id": 3, "cluster_id": None, "type": "040dissent", "plain_text": ""},
    ]
    path = write(tmp_path, bz2_csv("opinions", rows))
    stats = ReadStats()
    got = list(iter_rows(path, ["id", "cluster_id", "plain_text"], stats))
    assert got[0]["plain_text"] == rows[0]["plain_text"]
    assert got[1] == {"id": "3", "cluster_id": "", "plain_text": ""}
    assert (stats.rows, stats.bad_rows) == (2, 0)


def test_columns_by_header_name_and_unknown_columns(tmp_path):
    columns = ["new_first_column", "cluster_id", "id", "type", "plain_text"]
    data = bz2_csv(
        "opinions", [{"id": 7, "cluster_id": 8, "new_first_column": "x"}], columns=columns
    )
    got = list(iter_rows(write(tmp_path, data), ["id", "cluster_id"]))
    assert got == [{"id": "7", "cluster_id": "8"}]


def test_missing_column_is_an_error(tmp_path):
    path = write(tmp_path, bz2_csv("citations", [{"id": 1}]))
    with pytest.raises(IngestError, match="no column\\(s\\) nope"):
        list(iter_rows(path, ["id", "nope"]))


def test_oversized_field(tmp_path):
    big = "word " * 400_000  # 2 MB, over the stdlib's default 128 KB limit
    path = write(tmp_path, bz2_csv("opinions", [{"id": 1, "plain_text": big}]))
    assert list(iter_rows(path, ["plain_text"]))[0]["plain_text"] == big


def test_bad_rows_are_counted_and_skipped(tmp_path):
    text = '"id","volume"\n"1","10"\n"2"\n"3","30","extra"\n"4","40"\n'
    path = write(tmp_path, bz2.compress(text.encode()))
    stats = ReadStats()
    got = list(iter_rows(path, ["id", "volume"], stats))
    assert [r["id"] for r in got] == ["1", "4"]
    assert stats.bad_rows == 2


def test_corrupt_bz2_stops_with_a_clear_error(tmp_path):
    data = bytearray(bz2_csv("opinions", [{"id": i, "plain_text": "t" * 50} for i in range(50)]))
    data[len(data) // 2] ^= 0xFF
    path = write(tmp_path, bytes(data))
    with pytest.raises(IngestError, match="not a readable bz2 file"):
        list(iter_rows(path, ["id"]))
