"""Hybrid search over the Corpus: typed citations, full-text and vectors (brief R14-R16)."""

from collections.abc import Callable
from datetime import date

import psycopg

from lawyer_bot.config import Settings
from lawyer_bot.embedding import (
    EMBEDDING_DIMENSION,
    Embedder,
    check_dimension,
    check_vectors,
    get_embedder,
    require_extra,
)
from lawyer_bot.retrieval import store
from lawyer_bot.retrieval.fusion import pool_size, rank
from lawyer_bot.retrieval.models import SearchResult
from lawyer_bot.retrieval.query import citation_candidates, validate

DEFAULT_K = 10
DEFAULT_STATEMENT_TIMEOUT_MS = 10_000


def embed_query(embedder: Embedder, query: str) -> list[float]:
    """One vector for the query, embedded as is (bge-m3 needs no query prefix)."""
    check_dimension(embedder)
    vectors = embedder.embed([query])
    check_vectors(vectors, 1, EMBEDDING_DIMENSION)
    return vectors[0]


def search(
    conn: psycopg.Connection,
    query: str,
    *,
    state: str | None,
    k: int = DEFAULT_K,
    embedder: Embedder,
    reference_year: int | None = None,
    statement_timeout_ms: int = DEFAULT_STATEMENT_TIMEOUT_MS,
) -> list[SearchResult]:
    """The best k pieces for the query, best first, within the Jurisdiction filter.

    `state` is a Covered State (`GA`, `CA`, `TX`, any case) or None for federal Statutes
    and Regulations only. Raises QueryError for bad input before touching the database or
    the model, and EmbeddingSetupError if the embedder's dimension does not fit the
    database. `reference_year` (default: this year) is the year recency is measured from.
    The SQL runs in one transaction limited to `statement_timeout_ms` per statement; a
    timeout raises `psycopg.errors.QueryCanceled`.
    """
    query, state, k = validate(query, state, k)
    check_dimension(embedder)
    pool = pool_size(k)
    vector = embed_query(embedder, query)  # before the transaction opens
    with store.statement_timeout(conn, statement_timeout_ms):
        citation_rows = store.citation_pieces(conn, citation_candidates(query), state)
        keyword_rows = store.keyword_candidates(conn, query, state, pool)
        vector_rows = store.vector_candidates(conn, vector, state, pool)
    year = date.today().year if reference_year is None else reference_year
    return rank(citation_rows, keyword_rows, vector_rows, k, year)


class Retriever:
    """Searches with an embedder that is built on the first search and then reused.

    Constructing a Retriever loads no model, so callers that never search pay nothing.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        embedder_factory: Callable[[Settings], Embedder] = get_embedder,
    ) -> None:
        self.settings = settings
        self._embedder_factory = embedder_factory
        self._embedder: Embedder | None = None

    def embedder(self) -> Embedder:
        """The embedder, built (and its dimension checked) on first use."""
        if self._embedder is None:
            if self._embedder_factory is get_embedder:
                require_extra()
            embedder = self._embedder_factory(self.settings)
            check_dimension(embedder)
            self._embedder = embedder
        return self._embedder

    def search(
        self,
        conn: psycopg.Connection,
        query: str,
        *,
        state: str | None,
        k: int = DEFAULT_K,
        reference_year: int | None = None,
    ) -> list[SearchResult]:
        """Like `search`, with this Retriever's embedder."""
        validate(query, state, k)  # before the model is built
        return search(
            conn,
            query,
            state=state,
            k=k,
            embedder=self.embedder(),
            reference_year=reference_year,
            statement_timeout_ms=self.settings.search_statement_timeout_ms,
        )
