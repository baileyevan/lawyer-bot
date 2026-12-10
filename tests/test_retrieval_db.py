"""Milestone 4 AC3-AC5, AC8, AC11-AC14: retrieval SQL on a throwaway schema (needs the db).

Every test runs in its own schema; public.authority and public.piece are never read or
written. Vectors are controlled: `unit(angle)` lies in the plane of the first two
dimensions, so its cosine distance to `unit(0)` grows with the angle.
"""

import math
import re
from datetime import date
from pathlib import Path

import psycopg
import pytest
from psycopg.types.json import Jsonb

from lawyer_bot.db import apply_schema
from lawyer_bot.ingest.load import vector_literal
from lawyer_bot.retrieval import search, store

pytestmark = pytest.mark.db

AS_OF = date(2022, 11, 1)
RETRIEVAL_DIR = Path(__file__).parents[1] / "src" / "lawyer_bot" / "retrieval"
INDEXES = ("piece_text_fts_idx", "piece_embedding_hnsw_idx", "authority_citation_idx")


def unit(angle: float) -> list[float]:
    vector = [0.0] * 1024
    vector[0] = math.cos(math.radians(angle))
    vector[1] = math.sin(math.radians(angle))
    return vector


class QueryEmbedder:
    """Returns one fixed vector, whatever the text."""

    model_name = "BAAI/bge-m3"
    dimension = 1024

    def __init__(self, vector):
        self.vector = vector
        self.embedded = []

    def embed(self, texts):
        self.embedded.extend(texts)
        return [list(self.vector) for _ in texts]

    def truncated(self, texts):
        return [False for _ in texts]


@pytest.fixture
def conn(db_conn):
    apply_schema(db_conn)
    return db_conn


def add_authority(
    conn,
    citation,
    *,
    kind="statute",
    jurisdiction="GA",
    metadata=None,
    overruled=False,
    title=None,
):
    return conn.execute(
        """
        INSERT INTO authority
            (kind, jurisdiction, citation, title, source_url, as_of_date, metadata, overruled)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id
        """,
        [
            kind,
            jurisdiction,
            citation,
            title,
            f"https://example.test/{citation}",
            AS_OF,
            Jsonb(metadata or {}),
            overruled,
        ],
    ).fetchone()[0]


def add_piece(conn, authority_id, text, angle=None, position=0):
    embedding = None if angle is None else vector_literal(unit(angle))
    return conn.execute(
        "INSERT INTO piece (authority_id, position, text, embedding) "
        "VALUES (%s, %s, %s, %s::vector) RETURNING id",
        [authority_id, position, text, embedding],
    ).fetchone()[0]


def opinion_metadata(court_level="state_supreme", year=2010, covered=("GA",), **extra):
    metadata = {
        "court_id": "ga",
        "court_name": "Supreme Court of Georgia",
        "court_level": court_level,
        "year": year,
        **extra,
    }
    if covered is not None:
        metadata["covered_states"] = list(covered)
    return metadata


def citations(rows):
    return [row.citation for row in rows]


# --- AC3: keyword search ---


def test_keyword_ranks_by_ts_rank_cd(conn):
    best = add_piece(
        conn,
        add_authority(conn, "A"),
        "A landlord must return the security deposit. The deposit is held in escrow.",
    )
    other = add_piece(conn, add_authority(conn, "B"), "A deposit at a bank.")
    add_piece(conn, add_authority(conn, "C"), "Dogs must be leashed.")
    rows = store.keyword_candidates(conn, "can my landlord keep my security deposit", "GA", 50)
    assert [row.piece_id for row in rows] == [best, other]


def test_keyword_ties_break_by_piece_id(conn):
    ids = [add_piece(conn, add_authority(conn, f"T{i}"), "tenant deposit") for i in range(3)]
    rows = store.keyword_candidates(conn, "deposit", "GA", 50)
    assert [row.piece_id for row in rows] == sorted(ids)


def test_keyword_limit(conn):
    for i in range(5):
        add_piece(conn, add_authority(conn, f"L{i}"), "tenant deposit")
    assert len(store.keyword_candidates(conn, "deposit", "GA", 3)) == 3


@pytest.mark.parametrize(
    "query",
    [
        "deposit & | ! ( ) : * '",
        "deposit:* | !landlord's (escrow)",
        "o'brien's deposit\\ back\\slash",
        "'deposit' <-> & landlord",
    ],
)
def test_operator_characters_give_no_error(conn, query):
    piece_id = add_piece(conn, add_authority(conn, "A"), "The tenant's deposit.")
    rows = store.keyword_candidates(conn, query, "GA", 50)
    assert [row.piece_id for row in rows] == [piece_id]


@pytest.mark.parametrize("query", ["the of and is", "&|!():*'", "  ...  "])
def test_no_lexemes_gives_an_empty_list(conn, query):
    add_piece(conn, add_authority(conn, "A"), "the of and is deposit")
    assert store.keyword_candidates(conn, query, "GA", 50) == []


def test_keyword_expression_uses_the_gin_index(conn):
    add_piece(conn, add_authority(conn, "A"), "tenant deposit")
    conn.execute("SET enable_seqscan = off")
    plan = conn.execute(
        "EXPLAIN " + store.KEYWORD_SQL, {"query": "deposit", "state": "GA", "limit": 10}
    ).fetchall()
    assert "piece_text_fts_idx" in "\n".join(row[0] for row in plan)


# --- AC4: typed citations ---


def test_citation_match_comes_first_in_query_then_position_order(conn):
    escrow = add_authority(conn, "O.C.G.A. § 44-7-34")
    p1 = add_piece(conn, escrow, "Escrow part two", angle=80, position=1)
    p0 = add_piece(conn, escrow, "Escrow part one", angle=80, position=0)
    other = add_authority(conn, "O.C.G.A. § 44-7-35")
    q0 = add_piece(conn, other, "Return of deposit", angle=70)
    near = add_piece(conn, add_authority(conn, "O.C.G.A. § 1-1-1"), "Escrow deposit", angle=0)
    results = search(
        conn,
        "OCGA § 44-7-35 and 44-7-34(a) escrow on 2020-01-15",
        state="GA",
        k=10,
        embedder=QueryEmbedder(unit(0)),
    )
    ids = [r.piece_id for r in results]
    assert ids[:3] == [q0, p0, p1]
    assert [r.citation_match for r in results] == [True, True, True, False]
    assert ids[3] == near
    assert len(ids) == len(set(ids))


def test_citation_outside_the_filter_or_corpus_is_ignored(conn):
    ca = add_authority(conn, "O.C.G.A. § 9-9-9", jurisdiction="CA")
    add_piece(conn, ca, "unrelated text", angle=90)
    assert store.citation_pieces(conn, ["O.C.G.A. § 9-9-9", "O.C.G.A. § 1-2-3"], "GA") == []
    results = search(conn, "9-9-9", state="GA", embedder=QueryEmbedder(unit(0)))
    assert results == []


def test_citation_pieces_with_no_citations_runs_no_sql(conn):
    assert store.citation_pieces(None, [], "GA") == []


# --- AC5: vector search ---


def test_cosine_ordering_skips_null_embeddings(conn):
    far = add_piece(conn, add_authority(conn, "F"), "far", angle=60)
    near = add_piece(conn, add_authority(conn, "N"), "near", angle=10)
    mid = add_piece(conn, add_authority(conn, "M"), "mid", angle=30)
    add_piece(conn, add_authority(conn, "X"), "no embedding", angle=None)
    rows = store.vector_candidates(conn, unit(0), "GA", 50)
    assert [row.piece_id for row in rows] == [near, mid, far]


def test_vector_ties_break_by_piece_id(conn):
    ids = [add_piece(conn, add_authority(conn, f"T{i}"), "same", angle=20) for i in range(3)]
    assert [row.piece_id for row in store.vector_candidates(conn, unit(0), "GA", 50)] == ids


def test_search_embeds_the_query_once(conn):
    add_piece(conn, add_authority(conn, "A"), "deposit", angle=0)
    embedder = QueryEmbedder(unit(0))
    search(conn, "deposit", state="GA", embedder=embedder)
    assert embedder.embedded == ["deposit"]


# --- AC8: the filter cannot starve the index scan ---


@pytest.mark.parametrize("force_index", [False, True])
def test_filter_does_not_starve_vector_search(conn, force_index):
    for i in range(150):  # more nearer CA pieces than hnsw.ef_search looks at
        add_piece(
            conn,
            add_authority(conn, f"CA{i}", jurisdiction="CA"),
            "california",
            angle=i * 0.03,
        )
    ga = [
        add_piece(conn, add_authority(conn, f"GA{i}"), "georgia", angle=40 + i) for i in range(15)
    ]
    if force_index:
        # Make the planner take the HNSW index scan, as it does on a large, unselective
        # Corpus; otherwise it sorts the few allowed rows exactly.
        conn.execute("ANALYZE authority")
        conn.execute("ANALYZE piece")
        conn.execute("SET enable_sort = off")
        # pgvector 1.0 scans iteratively by default; turn that off for the session to show
        # that the search turns it back on for its own transaction.
        if store.supports_iterative_scan(conn):
            conn.execute("SET hnsw.iterative_scan = off")
        plan = conn.execute(
            "EXPLAIN " + store.VECTOR_SQL,
            {"vector": vector_literal(unit(0)), "state": "GA", "limit": 50},
        ).fetchall()
        assert "piece_embedding_hnsw_idx" in "\n".join(row[0] for row in plan)
    results = search(conn, "zzz", state="GA", k=10, embedder=QueryEmbedder(unit(0)))
    assert [r.piece_id for r in results] == ga[:10]


def test_set_local_does_not_leak(conn):
    conn.execute("SET hnsw.ef_search = 40")
    store.vector_candidates(conn, unit(0), "GA", 200)
    assert conn.execute("SHOW hnsw.ef_search").fetchone()[0] == "40"


def test_vector_search_in_a_non_autocommit_connection(test_schema_url, conn):
    add_piece(conn, add_authority(conn, "A"), "deposit", angle=0)
    with psycopg.connect(test_schema_url) as plain:
        plain.read_only = True
        plain.execute("SELECT 1")  # an implicit transaction is already open
        rows = store.vector_candidates(plain, unit(0), "GA", 50)
    assert citations(rows) == ["A"]


def test_iterative_scan_detected_from_extension_version(conn):
    version = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()[0]
    expected = tuple(int(x) for x in version.split(".")[:3]) >= (0, 8, 0)
    assert store.supports_iterative_scan(conn) is expected


# --- AC11: only retrievable_piece ---


def test_retrieval_sql_never_reads_piece_directly():
    for path in RETRIEVAL_DIR.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert not re.search(r"\b(?:FROM|JOIN)\s+piece\b", source, re.IGNORECASE), path.name
    for sql in (store.CITATION_SQL, store.KEYWORD_SQL, store.VECTOR_SQL):
        assert "FROM q CROSS JOIN retrievable_piece" in sql or "FROM retrievable_piece" in sql


def test_overruled_opinion_is_never_returned(conn):
    overruled = add_authority(
        conn,
        "O.C.G.A. § 44-7-34",
        kind="opinion",
        metadata=opinion_metadata(cluster_id="1"),
        overruled=True,
        title="Old v. Case",
    )
    add_piece(conn, overruled, "security deposit landlord escrow deposit", angle=0)
    good = add_piece(conn, add_authority(conn, "B"), "deposit", angle=45)
    query = "O.C.G.A. § 44-7-34 security deposit landlord escrow"
    assert store.citation_pieces(conn, ["O.C.G.A. § 44-7-34"], "GA") == []
    assert [r.piece_id for r in store.keyword_candidates(conn, query, "GA", 50)] == [good]
    assert [r.piece_id for r in store.vector_candidates(conn, unit(0), "GA", 50)] == [good]
    results = search(conn, query, state="GA", embedder=QueryEmbedder(unit(0)))
    assert [r.piece_id for r in results] == [good]


# --- AC12: the R15 Jurisdiction rule on all three routes ---


def _matrix(conn):
    rows = [
        ("GA statute", "statute", "GA", None),
        ("GA opinion", "opinion", "GA", opinion_metadata(cluster_id="1")),
        ("federal statute", "statute", "federal", None),
        ("federal regulation", "regulation", "federal", None),
        ("ca11 opinion", "opinion", "federal", opinion_metadata(covered=["GA"], cluster_id="2")),
        ("ca9 opinion", "opinion", "federal", opinion_metadata(covered=["CA"], cluster_id="3")),
        ("ca5 opinion", "opinion", "federal", opinion_metadata(covered=["TX"], cluster_id="4")),
        ("no covered", "opinion", "federal", opinion_metadata(covered=None, cluster_id="5")),
        ("empty covered", "opinion", "federal", opinion_metadata(covered=[], cluster_id="6")),
        ("CA statute", "statute", "CA", None),
        ("TX statute", "statute", "TX", None),
        ("CA opinion", "opinion", "CA", opinion_metadata(covered=["CA"], cluster_id="7")),
    ]
    for citation, kind, jurisdiction, metadata in rows:
        authority = add_authority(
            conn, citation, kind=kind, jurisdiction=jurisdiction, metadata=metadata
        )
        add_piece(conn, authority, "tenant deposit", angle=10)
    return [row[0] for row in rows]


EXPECTED = {
    "GA": {"GA statute", "GA opinion", "federal statute", "federal regulation", "ca11 opinion"},
    "CA": {"CA statute", "CA opinion", "federal statute", "federal regulation", "ca9 opinion"},
    "TX": {"TX statute", "federal statute", "federal regulation", "ca5 opinion"},
    None: {"federal statute", "federal regulation"},
}


@pytest.mark.parametrize("state", ["GA", "CA", "TX", None])
def test_jurisdiction_matrix_on_every_route(conn, state):
    every = _matrix(conn)
    expected = EXPECTED[state]
    assert set(citations(store.citation_pieces(conn, every, state))) == expected
    assert set(citations(store.keyword_candidates(conn, "deposit", state, 50))) == expected
    assert set(citations(store.vector_candidates(conn, unit(0), state, 50))) == expected
    results = search(conn, "deposit", state=state, k=50, embedder=QueryEmbedder(unit(0)))
    assert {r.citation for r in results} == expected


def test_opinion_display_fields(conn):
    authority = add_authority(
        conn,
        "300 Ga. 1",
        kind="opinion",
        metadata=opinion_metadata(year=2015, cluster_id="9"),
        title="Smith v. Jones",
    )
    add_piece(conn, authority, "deposit", angle=0)
    weird = add_authority(
        conn,
        "301 Ga. 2",
        kind="opinion",
        metadata=opinion_metadata(court_level=None, year="unknown", cluster_id="10"),
        title="Doe v. Roe",
    )
    add_piece(conn, weird, "deposit", angle=0)
    statute = add_authority(conn, "O.C.G.A. § 1-1-1", title="Heading")
    add_piece(conn, statute, "deposit", angle=0)
    results = {
        r.citation: r for r in search(conn, "deposit", state="GA", embedder=QueryEmbedder(unit(0)))
    }
    smith = results["300 Ga. 1"]
    assert (smith.case_name, smith.court, smith.court_level, smith.year) == (
        "Smith v. Jones",
        "Supreme Court of Georgia",
        "state_supreme",
        2015,
    )
    assert (smith.as_of_date, smith.source_url) == (AS_OF, "https://example.test/300 Ga. 1")
    assert results["301 Ga. 2"].year is None and results["301 Ga. 2"].court_level is None
    code = results["O.C.G.A. § 1-1-1"]
    assert (code.case_name, code.court, code.court_level, code.year, code.title) == (
        None,
        None,
        None,
        None,
        "Heading",
    )


# --- AC13, AC14: indexes on loaded data ---


def _snapshot(conn):
    authorities = conn.execute(
        "SELECT row_to_json(a)::text FROM authority a ORDER BY id"
    ).fetchall()
    pieces = conn.execute(
        "SELECT id, authority_id, position, text, embedding::text, metadata::text "
        "FROM piece ORDER BY id"
    ).fetchall()
    return authorities, pieces


def _indexes(conn):
    return dict(
        conn.execute(
            "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = current_schema()"
        ).fetchall()
    )


def test_indexes_build_over_loaded_data_without_changing_it(conn):
    for name in INDEXES:
        conn.execute(f"DROP INDEX {name}")  # a Milestone 3 database
    assert not set(INDEXES) & set(_indexes(conn))
    _matrix(conn)
    add_piece(conn, add_authority(conn, "no vector"), "text only", angle=None)
    before = _snapshot(conn)
    assert len(before[0]) == 13 and len(before[1]) == 13
    apply_schema(conn)
    apply_schema(conn)
    assert _snapshot(conn) == before
    indexes = _indexes(conn)
    assert "gin (to_tsvector('english'::regconfig, text))" in indexes["piece_text_fts_idx"]
    assert "hnsw (embedding vector_cosine_ops)" in indexes["piece_embedding_hnsw_idx"]
    assert "(citation)" in indexes["authority_citation_idx"]


def test_view_is_unchanged(conn):
    definition = conn.execute("SELECT pg_get_viewdef('retrievable_piece')").fetchone()[0]
    assert "overruled" in definition and "piece p" in definition


# --- Milestone 6 AC29: the statement timeout fires ---


def test_statement_timeout_cancels_a_slow_statement(conn):
    before = conn.execute("SHOW statement_timeout").fetchone()[0]
    with pytest.raises(psycopg.errors.QueryCanceled):
        with store.statement_timeout(conn, 1):
            conn.execute("SELECT pg_sleep(1)")
    assert isinstance(psycopg.errors.QueryCanceled("x"), psycopg.Error)
    assert conn.execute("SHOW statement_timeout").fetchone()[0] == before  # SET LOCAL only


def test_search_runs_under_the_statement_timeout(conn):
    add_piece(conn, add_authority(conn, "A"), "deposit", angle=0)
    results = search(
        conn, "deposit", state="GA", embedder=QueryEmbedder(unit(0)), statement_timeout_ms=5000
    )
    assert citations(results) == ["A"]
