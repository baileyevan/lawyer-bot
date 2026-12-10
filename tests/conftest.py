"""Shared fixtures. Database tests run in a throwaway Postgres schema."""

import uuid
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import conninfo

from lawyer_bot.config import Settings
from lawyer_bot.db import DatabaseError, connect, describe_target

SKIP_HINT = "run docker compose up -d db"


@pytest.fixture(scope="session")
def database_url() -> str:
    """DATABASE_URL, or skip the test if that database cannot be reached."""
    settings = Settings()
    try:
        with connect(settings, timeout=3):
            pass
    except DatabaseError:
        target = describe_target(settings.database_url)
        pytest.skip(f"database not reachable at {target}; {SKIP_HINT}")
    return settings.database_url


@pytest.fixture
def test_schema(database_url: str) -> Iterator[str]:
    """Create an empty schema for one test and drop it (with its tables) afterwards."""
    name = f"test_{uuid.uuid4().hex}"
    with psycopg.connect(database_url, autocommit=True) as admin:
        # Install pgvector in public first, so dropping the test schema never drops it.
        admin.execute("CREATE EXTENSION IF NOT EXISTS vector SCHEMA public")
        admin.execute(f'CREATE SCHEMA "{name}"')
    try:
        yield name
    finally:
        with psycopg.connect(database_url, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA IF EXISTS "{name}" CASCADE')


@pytest.fixture
def test_schema_url(database_url: str, test_schema: str) -> str:
    """A connection string whose search_path points at the test schema."""
    return conninfo.make_conninfo(database_url, options=f"-c search_path={test_schema},public")


@pytest.fixture
def db_conn(test_schema_url: str) -> Iterator[psycopg.Connection]:
    """An autocommit connection that works inside the test schema."""
    with psycopg.connect(test_schema_url, autocommit=True) as conn:
        yield conn
