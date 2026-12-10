"""Opt-in check against the real CourtListener bucket (Milestone 3 AC25). Deselected by
default; it lists the bucket only and downloads none of the large files:

uv run pytest -m network
"""

import pytest


@pytest.mark.network
def test_bucket_lists_a_complete_snapshot():
    from lawyer_bot.ingest.courtlistener_source import (
        KINDS,
        choose_snapshot,
        complete_snapshots,
        list_bucket,
    )
    from lawyer_bot.ingest.http import PoliteClient

    with PoliteClient() as client:
        snapshots = complete_snapshots(list_bucket(client))
    newest = choose_snapshot(snapshots, None)
    assert set(snapshots[newest]) == set(KINDS)
    assert snapshots[newest]["opinions"].size > 10 * 1024**3
