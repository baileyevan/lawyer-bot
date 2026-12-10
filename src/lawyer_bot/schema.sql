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

-- Milestone 3: overruled marking of Opinions (brief R12).
-- overruled_evidence lists the later Opinions in the Corpus that say this one was
-- overruled (citation, case name, cluster id, form, scope, sentence).
ALTER TABLE authority ADD COLUMN IF NOT EXISTS overruled BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE authority ADD COLUMN IF NOT EXISTS overruled_evidence JSONB NOT NULL DEFAULT '[]'::jsonb;

-- Only Opinions can be overruled.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conrelid = to_regclass('authority')
          AND conname = 'authority_overruled_opinion_only'
    ) THEN
        ALTER TABLE authority
            ADD CONSTRAINT authority_overruled_opinion_only CHECK (kind = 'opinion' OR NOT overruled);
    END IF;
END
$$;

-- One Authority per CourtListener cluster.
CREATE UNIQUE INDEX IF NOT EXISTS authority_opinion_cluster_id_key
    ON authority ((metadata->>'cluster_id'))
    WHERE kind = 'opinion';

-- The pieces retrieval may search (Milestone 4): those of Authorities not overruled.
CREATE OR REPLACE VIEW retrievable_piece AS
SELECT p.id, p.authority_id, p.position, p.text, p.embedding, p.metadata
FROM piece p
JOIN authority a ON a.id = p.authority_id
WHERE NOT a.overruled;

-- Milestone 4: retrieval indexes (brief R14). An index is built at once over the rows already
-- loaded, so `python -m lawyer_bot.db init` is enough: no re-ingest and no re-embedding.
-- No column is added, so no table is rewritten. Retrieval reads pieces through
-- retrievable_piece; Postgres inlines the view, so these indexes on piece still apply.
-- Full-text search: the keyword query must use exactly this expression.
CREATE INDEX IF NOT EXISTS piece_text_fts_idx ON piece USING gin (to_tsvector('english', text));
-- Vector search by cosine distance (embedding <=> query).
CREATE INDEX IF NOT EXISTS piece_embedding_hnsw_idx ON piece USING hnsw (embedding vector_cosine_ops);
-- Exact matches of typed citations.
CREATE INDEX IF NOT EXISTS authority_citation_idx ON authority (citation);
