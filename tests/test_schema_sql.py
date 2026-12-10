import re

import pytest

from lawyer_bot.db import schema_sql
from lawyer_bot.embedding import EMBEDDING_DIMENSION


@pytest.fixture(scope="module")
def sql() -> str:
    # Collapse whitespace so checks do not depend on column alignment.
    return re.sub(r"\s+", " ", schema_sql())


def test_creates_vector_extension(sql):
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql


@pytest.mark.parametrize("table", ["authority", "piece"])
def test_tables_are_idempotent(sql, table):
    assert f"CREATE TABLE IF NOT EXISTS {table} (" in sql


def test_every_create_is_idempotent(sql):
    creates = re.findall(r"CREATE (?:UNIQUE )?(TABLE|INDEX|EXTENSION) (\S+ \S+ \S+)", sql)
    assert creates
    for _kind, rest in creates:
        assert rest.startswith("IF NOT EXISTS")


def test_authority_columns(sql):
    assert "as_of_date DATE NOT NULL" in sql
    assert "citation TEXT NOT NULL" in sql
    assert "source_url TEXT NOT NULL" in sql
    assert "title TEXT," in sql
    assert "metadata JSONB NOT NULL DEFAULT '{}'" in sql
    assert "created_at TIMESTAMPTZ" in sql
    assert "UNIQUE (kind, jurisdiction, citation)" in sql


def test_kind_check(sql):
    assert "CHECK (kind IN ('statute', 'regulation', 'opinion'))" in sql


def test_jurisdiction_check(sql):
    assert "CHECK (jurisdiction IN ('federal', 'GA', 'CA', 'TX'))" in sql


def test_piece_columns(sql):
    assert "authority_id BIGINT NOT NULL REFERENCES authority (id) ON DELETE CASCADE" in sql
    assert "position INTEGER NOT NULL" in sql
    assert "text TEXT NOT NULL" in sql
    # Nullable, sized for the embedding model.
    assert "embedding vector(1024)," in sql
    assert "UNIQUE (authority_id, position)" in sql


def test_indexes(sql):
    assert "ON authority (jurisdiction)" in sql
    assert "ON piece (authority_id)" in sql


def test_no_conversation_storage(sql):
    # Brief R5: the server stores no chat content.
    for word in ("conversation", "message", "chat"):
        assert word not in sql.lower()


def test_embedding_dimension_matches_model(sql):
    # Every dimension written in schema.sql must be EMBEDDING_DIMENSION (AC19).
    dims = re.findall(r"vector\((\d+)\)", sql) + re.findall(
        r"vector_dims\(embedding\) <> (\d+)", sql
    )
    assert dims
    assert {int(d) for d in dims} == {EMBEDDING_DIMENSION}


def test_embedding_migration_block(sql):
    assert "DO $$" in sql and "END $$;" in sql
    assert "format_type(atttypid, atttypmod) <> 'vector(1024)'" in sql
    assert (
        "SET embedding = NULL WHERE embedding IS NOT NULL AND vector_dims(embedding) <> 1024" in sql
    )
    assert "ALTER TABLE piece ALTER COLUMN embedding TYPE vector(1024)" in sql
    # The NULLing happens before the type change.
    assert sql.index("SET embedding = NULL") < sql.index("ALTER COLUMN embedding TYPE")


# --- Milestone 3, AC19-AC21: overruled marking ---


def test_overruled_columns_are_added_idempotently(sql):
    assert (
        "ALTER TABLE authority ADD COLUMN IF NOT EXISTS overruled BOOLEAN NOT NULL DEFAULT false;"
        in sql
    )
    assert (
        "ALTER TABLE authority ADD COLUMN IF NOT EXISTS overruled_evidence JSONB NOT NULL "
        "DEFAULT '[]'::jsonb;" in sql
    )


def test_overruled_constraint_is_guarded(sql):
    block = sql[sql.index("authority_overruled_opinion_only") - 200 :]
    assert "IF NOT EXISTS ( SELECT 1 FROM pg_constraint" in block
    assert "CHECK (kind = 'opinion' OR NOT overruled)" in sql


def test_cluster_id_index_and_view(sql):
    assert (
        "CREATE UNIQUE INDEX IF NOT EXISTS authority_opinion_cluster_id_key "
        "ON authority ((metadata->>'cluster_id')) WHERE kind = 'opinion';" in sql
    )
    assert "CREATE OR REPLACE VIEW retrievable_piece AS" in sql
    assert "WHERE NOT a.overruled;" in sql


# --- Milestone 4, AC13: retrieval indexes ---


def test_retrieval_indexes(sql):
    assert (
        "CREATE INDEX IF NOT EXISTS piece_text_fts_idx ON piece "
        "USING gin (to_tsvector('english', text));" in sql
    )
    assert (
        "CREATE INDEX IF NOT EXISTS piece_embedding_hnsw_idx ON piece "
        "USING hnsw (embedding vector_cosine_ops);" in sql
    )
    assert "CREATE INDEX IF NOT EXISTS authority_citation_idx ON authority (citation);" in sql


def test_retrieval_adds_no_column(sql):
    block = sql[sql.index("Milestone 4") :]
    assert "ALTER TABLE" not in block and "tsvector GENERATED" not in block


def test_keyword_query_uses_the_index_expression():
    from lawyer_bot.retrieval.store import KEYWORD_SQL, TSVECTOR

    assert TSVECTOR == "to_tsvector('english', rp.text)"
    assert f"{TSVECTOR} @@ q.tsq" in KEYWORD_SQL
