"""Database access and the `python -m lawyer_bot.db` command line.

Error messages name only the host and port of the database, never the full
DATABASE_URL, because the URL carries the password.
"""

import argparse
import sys
from importlib import resources

import psycopg
from psycopg import conninfo
from pydantic import ValidationError

from lawyer_bot.config import Settings, get_settings

CONNECT_TIMEOUT_SECONDS = 5
DEFAULT_HOST = "localhost"
DEFAULT_PORT = "5432"


class DatabaseError(Exception):
    """A database problem, with a message that is safe to print."""


def describe_target(database_url: str) -> str:
    """Return `host:port` for a connection string, without credentials."""
    try:
        params = conninfo.conninfo_to_dict(database_url)
    except psycopg.ProgrammingError as exc:
        # The parser's message can quote the string, so do not include it.
        raise DatabaseError("DATABASE_URL is not a valid connection string") from exc
    host = params.get("host") or params.get("hostaddr") or DEFAULT_HOST
    port = params.get("port") or DEFAULT_PORT
    return f"{host}:{port}"


def _safe_reason(exc: BaseException, database_url: str) -> str:
    """First line of a driver error, with the password redacted if it appears."""
    lines = str(exc).strip().splitlines()
    reason = lines[0].strip() if lines else type(exc).__name__
    try:
        password = conninfo.conninfo_to_dict(database_url).get("password")
    except psycopg.ProgrammingError:
        password = None
    if password:
        reason = reason.replace(str(password), "***")
    return reason


def connect(
    settings: Settings | None = None, *, timeout: int = CONNECT_TIMEOUT_SECONDS
) -> psycopg.Connection:
    """Open a connection to DATABASE_URL, raising DatabaseError if it cannot be reached."""
    database_url = (settings or get_settings()).database_url
    target = describe_target(database_url)
    try:
        return psycopg.connect(database_url, connect_timeout=timeout)
    except psycopg.Error as exc:
        reason = _safe_reason(exc, database_url)
        raise DatabaseError(f"cannot connect to the database at {target}: {reason}") from exc


INIT_HINT = "run: uv run python -m lawyer_bot.db init"
CHECK_SQL = "SELECT 1 FROM retrievable_piece LIMIT 1"


def check_corpus_tables(conn: psycopg.Connection, settings: Settings) -> None:
    """Raise DatabaseError (safe to print) unless the Corpus tables and the retrieval
    view can be read."""
    target = describe_target(settings.database_url)
    try:
        with conn.transaction():
            conn.execute(CHECK_SQL)
    except psycopg.errors.UndefinedTable as exc:
        raise DatabaseError(
            f"the database at {target} has no Corpus tables or retrieval view; {INIT_HINT}"
        ) from exc
    except psycopg.Error as exc:
        reason = _safe_reason(exc, settings.database_url)
        raise DatabaseError(f"the database at {target} cannot be read: {reason}") from exc


def schema_sql() -> str:
    """Return the text of the packaged schema.sql."""
    return resources.files("lawyer_bot").joinpath("schema.sql").read_text(encoding="utf-8")


def apply_schema(conn: psycopg.Connection) -> None:
    """Apply schema.sql in one transaction. Safe to run repeatedly."""
    with conn.transaction():
        conn.execute(schema_sql())


def _init(settings: Settings) -> str:
    target = describe_target(settings.database_url)
    with connect(settings) as conn:
        try:
            apply_schema(conn)
        except psycopg.Error as exc:
            reason = _safe_reason(exc, settings.database_url)
            raise DatabaseError(f"could not apply the schema at {target}: {reason}") from exc
    return f"Schema applied to the database at {target}."


def _settings_error(exc: ValidationError) -> str:
    problems = "; ".join(
        f"{'.'.join(str(part) for part in err['loc']) or 'settings'}: {err['msg']}"
        for err in exc.errors(include_input=False, include_url=False)
    )
    return f"invalid settings: {problems}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lawyer_bot.db", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="apply schema.sql to the database at DATABASE_URL")
    args = parser.parse_args(argv)

    try:
        settings = Settings()
        if args.command == "init":
            print(_init(settings))
    except ValidationError as exc:
        print(f"error: {_settings_error(exc)}", file=sys.stderr)
        return 2
    except DatabaseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
