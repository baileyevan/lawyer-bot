"""The SQL of retrieval: citation, full-text and vector candidates (brief R14, R15).

Every route reads pieces only from the `retrievable_piece` view, so overruled Opinions
are never returned (R12), and applies the same Jurisdiction rule (R15). The query text
and vector reach SQL only as bound parameters. Nothing here logs or stores the query (R5).
"""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import psycopg

from lawyer_bot.ingest.load import vector_literal
from lawyer_bot.retrieval.models import Candidate

# hnsw.ef_search is at least this, so the Jurisdiction filter cannot starve the index scan.
MIN_EF_SEARCH = 100
# pgvector version that added hnsw.iterative_scan.
ITERATIVE_SCAN_VERSION = (0, 8, 0)

_COLUMNS = """
    rp.id, rp.authority_id, rp.position, rp.text,
    a.kind, a.jurisdiction, a.citation, a.title, a.source_url, a.as_of_date,
    a.metadata->>'case_name', a.metadata->>'court_name', a.metadata->>'court_id',
    a.metadata->>'court_level', a.metadata->>'year'
"""

_FROM = "retrievable_piece rp JOIN authority a ON a.id = rp.authority_id"

# R15. With state S: S's own Authorities, federal Statutes and Regulations, and federal
# (circuit) Opinions whose metadata.covered_states lists S. With state NULL (federal
# only), the first and last tests are NULL, so only federal Statutes and Regulations pass.
JURISDICTION_FILTER = """(
    a.jurisdiction = %(state)s::text
    OR (
        a.jurisdiction = 'federal'
        AND (a.kind <> 'opinion' OR coalesce(a.metadata->'covered_states' ? %(state)s::text, false))
    )
)"""

# Must equal the expression of piece_text_fts_idx in schema.sql, so the GIN index is used.
TSVECTOR = "to_tsvector('english', rp.text)"

CITATION_SQL = f"""
SELECT {_COLUMNS}
FROM {_FROM}
WHERE a.citation = ANY(%(citations)s::text[])
  AND {JURISDICTION_FILTER}
ORDER BY array_position(%(citations)s::text[], a.citation), rp.position, rp.id
"""

# The OR tsquery is built in SQL from the query's English lexemes (stop words removed).
# Each lexeme is quoted for tsquery input (backslashes and quotes doubled), so operator
# characters in the query are plain text. No lexemes gives a NULL tsquery and no rows.
KEYWORD_SQL = f"""
WITH lexeme AS (
    SELECT unnest(tsvector_to_array(to_tsvector('english', %(query)s::text))) AS word
), q AS (
    SELECT string_agg(
        '''' || replace(replace(word, chr(92), chr(92) || chr(92)), '''', '''''') || '''',
        ' | '
    )::tsquery AS tsq
    FROM lexeme
)
SELECT {_COLUMNS}, ts_rank_cd({TSVECTOR}, q.tsq) AS keyword_score
FROM q CROSS JOIN {_FROM}
WHERE q.tsq IS NOT NULL
  AND {TSVECTOR} @@ q.tsq
  AND {JURISDICTION_FILTER}
ORDER BY keyword_score DESC, rp.id
LIMIT %(limit)s
"""

# The inner query orders by distance alone, which the HNSW index can serve (a second sort
# key would stop the planner from using it); the outer query breaks ties by piece id.
VECTOR_SQL = f"""
SELECT * FROM (
    SELECT {_COLUMNS}, rp.embedding <=> %(vector)s::vector AS distance
    FROM {_FROM}
    WHERE rp.embedding IS NOT NULL
      AND {JURISDICTION_FILTER}
    ORDER BY distance
    LIMIT %(limit)s
) nearest
ORDER BY distance, id
"""

_INTEGER = re.compile(r"-?\d+")


def _year(value: str | None) -> int | None:
    if value is None or not _INTEGER.fullmatch(value.strip()):
        return None
    return int(value)


def _candidate(row: tuple[Any, ...]) -> Candidate:
    (
        piece_id,
        authority_id,
        position,
        text,
        kind,
        jurisdiction,
        citation,
        title,
        source_url,
        as_of_date,
        case_name,
        court_name,
        court_id,
        court_level,
        year,
    ) = row[:15]
    opinion = kind == "opinion"
    return Candidate(
        piece_id=piece_id,
        authority_id=authority_id,
        position=position,
        text=text,
        kind=kind,
        jurisdiction=jurisdiction,
        citation=citation,
        title=title,
        source_url=source_url,
        as_of_date=as_of_date,
        # The Opinion loader stores the case name as the Authority's title.
        case_name=(case_name or title) if opinion else None,
        court=(court_name or court_id) if opinion else None,
        court_level=court_level if opinion else None,
        year=_year(year) if opinion else None,
    )


def citation_pieces(
    conn: psycopg.Connection, citations: list[str], state: str | None
) -> list[Candidate]:
    """Pieces of the Authorities with these exact citations, in citation then position
    order. Citations not in the Corpus or outside the Jurisdiction filter give nothing."""
    if not citations:
        return []
    rows = conn.execute(CITATION_SQL, {"citations": list(citations), "state": state}).fetchall()
    return [_candidate(row) for row in rows]


def keyword_candidates(
    conn: psycopg.Connection, query: str, state: str | None, limit: int
) -> list[Candidate]:
    """Pieces matching any English lexeme of the query, best `ts_rank_cd` first."""
    rows = conn.execute(KEYWORD_SQL, {"query": query, "state": state, "limit": limit})
    return [_candidate(row) for row in rows.fetchall()]


@contextmanager
def statement_timeout(conn: psycopg.Connection, ms: int) -> Iterator[None]:
    """Run the block in one transaction whose statements are cancelled after `ms`
    milliseconds. A cancelled statement raises `psycopg.errors.QueryCanceled`."""
    # SET cannot take bound parameters; only a positive int is formatted in.
    if isinstance(ms, bool) or not isinstance(ms, int) or ms <= 0:
        raise ValueError("the statement timeout must be a positive whole number of ms")
    with conn.transaction():
        conn.execute(f"SET LOCAL statement_timeout = {int(ms)}")
        yield


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


def supports_iterative_scan(conn: psycopg.Connection) -> bool:
    """Whether the installed pgvector has `hnsw.iterative_scan` (0.8.0 or later)."""
    row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
    return row is not None and _version(row[0]) >= ITERATIVE_SCAN_VERSION


def vector_candidates(
    conn: psycopg.Connection, vector: list[float], state: str | None, limit: int
) -> list[Candidate]:
    """Pieces nearest the query vector by cosine distance, nearest first.

    The HNSW index scan looks at `hnsw.ef_search` neighbours and the Jurisdiction filter
    is applied after it, so ef_search is raised to the pool size, and iterative scans
    (pgvector 0.8.0+) keep scanning until `limit` allowed pieces are found.
    """
    # SET cannot take bound parameters; this integer comes from the validated k only.
    ef_search = max(int(limit), MIN_EF_SEARCH)
    with conn.transaction():
        iterative = supports_iterative_scan(conn)
        conn.execute(f"SET LOCAL hnsw.ef_search = {ef_search}")
        if iterative:
            conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
        rows = conn.execute(
            VECTOR_SQL, {"vector": vector_literal(vector), "state": state, "limit": limit}
        ).fetchall()
    return [_candidate(row) for row in rows]
