-- Lawyer Bot schema: Authorities (Statutes, Regulations, Opinions) and their pieces.
-- Idempotent: safe to run on every start. Applied by Postgres init on a fresh volume
-- and by `python -m lawyer_bot.db init` on an existing one.

CREATE EXTENSION IF NOT EXISTS vector;

-- One primary legal source in the Corpus.
-- metadata holds kind-specific fields: hierarchy path, court, decision year, case name.
CREATE TABLE IF NOT EXISTS authority (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    kind         TEXT NOT NULL CHECK (kind IN ('statute', 'regulation', 'opinion')),
    jurisdiction TEXT NOT NULL CHECK (jurisdiction IN ('federal', 'GA', 'CA', 'TX')),
    citation     TEXT NOT NULL,
    title        TEXT,
    source_url   TEXT NOT NULL,
    as_of_date   DATE NOT NULL,
    metadata     JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT authority_kind_jurisdiction_citation_key UNIQUE (kind, jurisdiction, citation)
);

CREATE INDEX IF NOT EXISTS authority_jurisdiction_idx ON authority (jurisdiction);

-- A retrievable piece (chunk) of an Authority, in order.
-- embedding is nullable and sized for the embedding model (BAAI/bge-m3, 1024 dimensions).
-- It must equal lawyer_bot.embedding.EMBEDDING_DIMENSION; a model with another
-- dimension needs a new migration.
CREATE TABLE IF NOT EXISTS piece (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    authority_id BIGINT NOT NULL REFERENCES authority (id) ON DELETE CASCADE,
    position     INTEGER NOT NULL,
    text         TEXT NOT NULL,
    embedding    vector(1024),
    metadata     JSONB NOT NULL DEFAULT '{}'::jsonb,
    CONSTRAINT piece_authority_id_position_key UNIQUE (authority_id, position)
);

CREATE INDEX IF NOT EXISTS piece_authority_id_idx ON piece (authority_id);

-- Migration from Milestone 1, where embedding was a vector with no dimension.
-- Embeddings of another dimension cannot be kept, so they are cleared (set to NULL)
-- before the column type is fixed. Runs only while the type is not vector(1024).
DO $$
BEGIN
    IF EXISTS (
        SELECT 1
        FROM pg_attribute
        WHERE attrelid = to_regclass('piece')
          AND attname = 'embedding'
          AND NOT attisdropped
          AND format_type(atttypid, atttypmod) <> 'vector(1024)'
    ) THEN
        UPDATE piece SET embedding = NULL
        WHERE embedding IS NOT NULL AND vector_dims(embedding) <> 1024;
        ALTER TABLE piece ALTER COLUMN embedding TYPE vector(1024);
    END IF;
END
$$;
