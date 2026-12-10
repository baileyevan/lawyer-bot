"""Milestone 7 AC29: searches through the web pool leave no settings behind (needs the db).

The test runs in its own schema; public tables are never read or written.
"""

from datetime import date

import psycopg
import pytest
from psycopg.types.json import Jsonb

from fixtures.ga_odt import FakeEmbedder
from fixtures.web import web_settings
from lawyer_bot.db import apply_schema
from lawyer_bot.ingest.load import vector_literal
from lawyer_bot.retrieval import Retriever
from lawyer_bot.web.services import database_check, make_search_fn, open_pool

pytestmark = pytest.mark.db


def add_statute(conn) -> None:
    authority_id = conn.execute(
        """
        INSERT INTO authority
            (kind, jurisdiction, citation, title, source_url, as_of_date, metadata)
        VALUES ('statute', 'GA', 'O.C.G.A. § 44-7-34', 'Return of security deposit',
                'https://example.test/44-7-34', %s, %s)
        RETURNING id
        """,
        [date(2022, 11, 1), Jsonb({})],
    ).fetchone()[0]
    vector = [0.0] * 1024
    vector[1] = 1.0
    conn.execute(
        "INSERT INTO piece (authority_id, position, text, embedding) "
        "VALUES (%s, 0, %s, %s::vector)",
        [authority_id, "A landlord shall return the security deposit.", vector_literal(vector)],
    )


def server_default(conn, name: str) -> str:
    return conn.execute("SELECT reset_val FROM pg_settings WHERE name = %s", [name]).fetchone()[0]


def test_set_local_does_not_leak_on_a_pooled_connection(db_conn, test_schema_url):
    apply_schema(db_conn)
    add_statute(db_conn)
    settings = web_settings(database_url=test_schema_url, search_statement_timeout_ms=1234)
    pool = open_pool(settings, max_size=1)
    try:
        retriever = Retriever(settings, embedder_factory=lambda s: FakeEmbedder())
        search_fn = make_search_fn(pool, retriever)
        first = search_fn("security deposit landlord", "GA", 5)
        second = search_fn("return the deposit", "GA", 5)
        assert [r.citation for r in first] == ["O.C.G.A. § 44-7-34"]
        assert second
        database_check(pool)()
        with pool.connection() as conn:
            # The same (only) connection the searches used.
            assert conn.read_only is True
            assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
            with conn.transaction():
                timeout = conn.execute("SHOW statement_timeout").fetchone()[0]
                assert timeout != "1234ms"
                default_timeout = server_default(conn, "statement_timeout")
                assert (
                    conn.execute(
                        "SELECT setting FROM pg_settings WHERE name = 'statement_timeout'"
                    ).fetchone()[0]
                    == default_timeout
                )
                ef_search = conn.execute("SHOW hnsw.ef_search").fetchone()[0]
                assert ef_search == server_default(conn, "hnsw.ef_search")
            assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
    finally:
        pool.close()


def test_pool_connections_are_read_only(db_conn, test_schema_url):
    apply_schema(db_conn)
    settings = web_settings(database_url=test_schema_url)
    pool = open_pool(settings, max_size=1)
    try:
        with pool.connection() as conn:
            with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
                with conn.transaction():
                    conn.execute("CREATE TABLE should_not_exist (id int)")
    finally:
        pool.close()


def test_pool_size_follows_the_concurrency_setting(database_url):
    settings = web_settings(database_url=database_url, web_max_concurrent_answers=3)
    pool = open_pool(settings)
    try:
        assert pool.max_size == 4 and pool.timeout == 5.0
    finally:
        pool.close()
