"""Milestone 4 AC17: a real bge-m3 query through `Retriever` on a test schema. Opt-in:

uv run --extra embed pytest -m embed_model
"""

import pytest
from psycopg.types.json import Jsonb

from lawyer_bot.config import Settings
from lawyer_bot.db import apply_schema
from lawyer_bot.embedding import EMBEDDING_DIMENSION
from lawyer_bot.ingest.load import vector_literal
from lawyer_bot.retrieval import Retriever
from lawyer_bot.retrieval.core import embed_query

pytestmark = [pytest.mark.embed_model, pytest.mark.db]

TEXTS = {
    "O.C.G.A. § 44-7-34": (
        "A landlord shall return the tenant's security deposit within one month after the "
        "lease ends, less any sums for damage to the premises."
    ),
    "O.C.G.A. § 40-6-391": (
        "A person shall not drive any moving vehicle while under the influence of alcohol."
    ),
    "O.C.G.A. § 19-6-15": "Child support is computed from the gross income of both parents.",
}


@pytest.fixture(scope="module")
def retriever():
    pytest.importorskip("sentence_transformers", reason="needs: uv sync --extra embed")
    from lawyer_bot.embedding import get_embedder

    built = []

    def factory(settings):
        built.append(settings)
        return get_embedder(settings)

    retriever = Retriever(Settings(_env_file=None), embedder_factory=factory)
    retriever.built = built
    return retriever


def test_query_vector_is_1024_d_unit_norm(retriever):
    vector = embed_query(retriever.embedder(), "can my landlord keep my deposit")
    assert len(vector) == EMBEDDING_DIMENSION
    assert abs(sum(x * x for x in vector) ** 0.5 - 1.0) < 1e-3


def test_semantic_match_ranks_first(db_conn, retriever):
    apply_schema(db_conn)
    embedder = retriever.embedder()
    vectors = embedder.embed(list(TEXTS.values()))
    for (citation, text), vector in zip(TEXTS.items(), vectors, strict=True):
        authority_id = db_conn.execute(
            "INSERT INTO authority "
            "(kind, jurisdiction, citation, source_url, as_of_date, metadata) "
            "VALUES ('statute', 'GA', %s, 'https://example.test', '2022-11-01', %s) RETURNING id",
            [citation, Jsonb({})],
        ).fetchone()[0]
        db_conn.execute(
            "INSERT INTO piece (authority_id, position, text, embedding) "
            "VALUES (%s, 0, %s, %s::vector)",
            [authority_id, text, vector_literal(vector)],
        )
    # No word of the query is in the matching text's lexemes except via meaning.
    results = retriever.search(db_conn, "my apartment owner won't give back my money", state="GA")
    assert results[0].citation == "O.C.G.A. § 44-7-34"
    assert results[0].vector_rank == 1
    assert len(retriever.built) == 1
