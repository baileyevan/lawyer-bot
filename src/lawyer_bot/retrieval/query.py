"""Validation of a search query, and the citations typed in it (brief R14, R15).

The query text is untrusted. It is checked here before any database call or embedding,
and error messages never repeat it (brief R5).
"""

import re

from lawyer_bot.ingest.statute_cites import find_ga_in_query

COVERED_STATES = ("GA", "CA", "TX")
MAX_QUERY_CHARS = 1_000
MIN_K = 1
MAX_K = 50


class QueryError(ValueError):
    """A search request that cannot be run. The message is safe to print."""


# NUL, which Postgres text cannot hold, and lone surrogates, which cannot be encoded.
_UNSUPPORTED = re.compile("[\x00\ud800-\udfff]")


def check_characters(text: str) -> None:
    """Raise QueryError if the text holds a NUL or a lone surrogate (U+D800-U+DFFF). The
    message does not repeat the text."""
    if _UNSUPPORTED.search(text):
        raise QueryError("the query contains unsupported characters")


def normalise_state(state: object) -> str | None:
    """`GA`, `CA` or `TX` in upper case, or None for federal Authorities only."""
    if state is None:
        return None
    if isinstance(state, str) and state.strip().upper() in COVERED_STATES:
        return state.strip().upper()
    raise QueryError(f"state must be one of {', '.join(COVERED_STATES)}")


def validate(query: object, state: object, k: object) -> tuple[str, str | None, int]:
    """Return the query (stripped), the normalised state and k, or raise QueryError."""
    if not isinstance(query, str) or not query.strip():
        raise QueryError("the query is empty")
    if len(query) > MAX_QUERY_CHARS:
        raise QueryError(f"the query is longer than {MAX_QUERY_CHARS:,} characters")
    check_characters(query)
    if isinstance(k, bool) or not isinstance(k, int) or not MIN_K <= k <= MAX_K:
        raise QueryError(f"k must be a whole number from {MIN_K} to {MAX_K}")
    return query.strip(), normalise_state(state), k


def citation_candidates(query: str) -> list[str]:
    """Canonical citations typed in the query, in order. Only Georgia Statute patterns
    exist so far; other typed citations are left to full-text and vector search."""
    return find_ga_in_query(query)
