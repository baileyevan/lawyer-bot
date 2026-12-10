"""What the web server needs to answer: search, the answering model and health checks.

`build_services` runs once at startup, before the server accepts requests: it builds the
provider, checks the database and its Corpus tables, opens a small pool of read-only
connections and loads the embedding model. A database or embedding problem raises (the
server does not start); an unreachable answering model does not.
"""

import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from psycopg_pool import ConnectionPool, PoolTimeout

from lawyer_bot.answering.answerer import SearchFn
from lawyer_bot.answering.llm import ChatProvider, get_provider
from lawyer_bot.config import Settings
from lawyer_bot.db import DatabaseError, check_corpus_tables, connect, describe_target
from lawyer_bot.embedding import Embedder, get_embedder, require_extra
from lawyer_bot.retrieval import Retriever, SearchResult

POOL_TIMEOUT_SECONDS = 5.0
HEALTH_TTL_SECONDS = 10.0
HEALTH_DB_TIMEOUT_SECONDS = 2.0
CHECK_NAMES = ("database", "search_model", "answering_model")
# Fixed reasons a check is not ok. Never an exception message, a URL or a key.
CHECK_REASONS: dict[str, str] = {
    "database": "unreachable",
    "search_model": "not loaded",
    "answering_model": "unreachable",
}

Check = Callable[[], None]


class Pool(Protocol):
    def connection(self, timeout: float | None = None) -> Any: ...

    def close(self) -> None: ...


def _stderr(message: str) -> None:
    print(message, file=sys.stderr)


class CachedHealth:
    """Runs the named checks at most once per `ttl` seconds. A check passes when it
    returns; any exception turns into the fixed reason for that check."""

    def __init__(
        self,
        checks: dict[str, Check],
        *,
        clock: Callable[[], float] = time.monotonic,
        ttl: float = HEALTH_TTL_SECONDS,
    ) -> None:
        self._checks = checks
        self._clock = clock
        self._ttl = ttl
        self._lock = threading.Lock()
        self._cached: dict[str, Any] | None = None
        self._at = 0.0

    def __call__(self) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            if self._cached is None or now - self._at >= self._ttl:
                self._cached = self._run()
                self._at = now
            return self._cached

    def _run(self) -> dict[str, Any]:
        results: dict[str, str] = {}
        for name, check in self._checks.items():
            try:
                check()
            except Exception:  # a failed check is a fixed reason, never its message
                results[name] = CHECK_REASONS.get(name, "unavailable")
            else:
                results[name] = "ok"
        ok = all(value == "ok" for value in results.values())
        return {"status": "ok" if ok else "unavailable", "checks": results}


@dataclass
class Services:
    """The server's collaborators. `health()` returns the cached health report."""

    search_fn: SearchFn
    provider: ChatProvider
    health: Callable[[], dict[str, Any]]
    ping: Check | None = None
    _closers: list[Callable[[], None]] = field(default_factory=list, repr=False)

    def close(self) -> None:
        for closer in reversed(self._closers):
            closer()
        self._closers.clear()


def _configure(conn: Any) -> None:
    conn.read_only = True


def open_pool(settings: Settings, *, max_size: int | None = None) -> ConnectionPool:
    """A pool of read-only connections, `WEB_MAX_CONCURRENT_ANSWERS + 1` at most, with
    5 s connect and checkout timeouts. Raises DatabaseError when it cannot connect."""
    size = max_size if max_size is not None else settings.web_max_concurrent_answers + 1
    pool = ConnectionPool(
        settings.database_url,
        min_size=1,
        max_size=size,
        kwargs={"connect_timeout": int(POOL_TIMEOUT_SECONDS)},
        configure=_configure,
        check=ConnectionPool.check_connection,
        timeout=POOL_TIMEOUT_SECONDS,
        name="lawyer_bot_web",
        open=False,
    )
    try:
        pool.open(wait=True, timeout=POOL_TIMEOUT_SECONDS)
    except PoolTimeout:
        pool.close()
        target = describe_target(settings.database_url)
        raise DatabaseError(f"cannot connect to the database at {target}") from None
    return pool


def make_search_fn(pool: Pool, retriever: Retriever) -> SearchFn:
    """A search over one pooled connection per call. The search's SET LOCAL settings stay
    inside its own transaction, so nothing leaks to the next user of the connection."""

    def search_fn(query: str, state: str | None, k: int) -> list[SearchResult]:
        with pool.connection(timeout=POOL_TIMEOUT_SECONDS) as conn:
            return retriever.search(conn, query, state=state, k=k)

    return search_fn


def database_check(pool: Pool) -> Check:
    def check() -> None:
        with pool.connection(timeout=HEALTH_DB_TIMEOUT_SECONDS) as conn:
            with conn.transaction():
                conn.execute("SELECT 1")

    return check


def search_model_check(retriever: Retriever) -> Check:
    def check() -> None:
        retriever.embedder()

    return check


def answering_model_check(provider: ChatProvider) -> Check:
    def check() -> None:
        ping = getattr(provider, "ping", None)
        if ping is not None:
            ping()

    return check


def build_services(
    settings: Settings,
    *,
    embedder_factory: Callable[[Settings], Embedder] | None = None,
    provider: ChatProvider | None = None,
    connect_fn: Callable[[Settings], Any] = connect,
    pool_factory: Callable[[Settings], Pool] = open_pool,
    clock: Callable[[], float] = time.monotonic,
    notify: Callable[[str], None] = _stderr,
) -> Services:
    """Build and check everything once, in order: the embed extra, the provider, the
    database and its tables, the pool and the embedding model. Raises EmbeddingSetupError,
    LlmError or DatabaseError (all with messages safe to print)."""
    if embedder_factory is None:
        require_extra()  # before connecting, so a missing extra fails fast
        embedder_factory = get_embedder
    closers: list[Callable[[], None]] = []
    try:
        if provider is None:
            owned = get_provider(settings, warn=notify)
            closers.append(owned.close)
            provider = owned
        with connect_fn(settings) as conn:
            conn.read_only = True
            check_corpus_tables(conn, settings)
        pool = pool_factory(settings)
        closers.append(pool.close)
        retriever = Retriever(settings, embedder_factory=embedder_factory)
        notify("Loading the search model...")
        retriever.embedder()  # once, before serving; a setup problem fails here
    except BaseException:
        for closer in reversed(closers):
            closer()
        raise
    ping = answering_model_check(provider)
    health = CachedHealth(
        {
            "database": database_check(pool),
            "search_model": search_model_check(retriever),
            "answering_model": ping,
        },
        clock=clock,
    )
    return Services(
        search_fn=make_search_fn(pool, retriever),
        provider=provider,
        health=health,
        ping=ping,
        _closers=closers,
    )
