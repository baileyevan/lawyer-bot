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
-- embedding has no fixed dimension until the embedding model is chosen (Milestone 2).
CREATE TABLE IF NOT EXISTS piece (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    authority_id BIGINT NOT NULL REFERENCES authority (id) ON DELETE CASCADE,
    position     INTEGER NOT NULL,
    text         TEXT NOT NULL,
    embedding    vector,
    metadata     JSONB NOT NULL DEFAULT '{}'::jsonb,
    CONSTRAINT piece_authority_id_position_key UNIQUE (authority_id, position)
);

CREATE INDEX IF NOT EXISTS piece_authority_id_idx ON piece (authority_id);
