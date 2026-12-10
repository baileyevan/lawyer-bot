"""Opt-in checks against the real source and model (AC21). Deselected by default:

uv run pytest -m network
uv run --extra embed pytest -m embed_model
"""

import pytest

from lawyer_bot.embedding import EMBEDDING_DIMENSION


@pytest.mark.network
def test_archive_metadata_has_release86_title_44():
    from lawyer_bot.ingest.georgia_source import METADATA_URL, discover_releases
    from lawyer_bot.ingest.http import PoliteClient

    with PoliteClient() as client:
        releases = discover_releases(client.get_json(METADATA_URL))
    assert "44" in releases["release86.2022.11"]


@pytest.mark.embed_model
def test_bge_m3_embeds_two_strings():
    from lawyer_bot.config import Settings
    from lawyer_bot.embedding import get_embedder

    embedder = get_embedder(Settings(_env_file=None))
    vectors = embedder.embed(["security deposit", "statute of limitations"])
    assert embedder.dimension == EMBEDDING_DIMENSION
    assert [len(v) for v in vectors] == [EMBEDDING_DIMENSION, EMBEDDING_DIMENSION]
    norm = sum(x * x for x in vectors[0]) ** 0.5
    assert abs(norm - 1.0) < 1e-3
