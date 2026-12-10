import os
import socket
import subprocess
import sys

import psycopg
import pytest

from lawyer_bot.db import apply_schema, main

DB_PASSWORD = "s3cret-pass-word"


def insert_authority(conn, **overrides):
    row = {
        "kind": "statute",
        "jurisdiction": "GA",
        "citation": "O.C.G.A. § 44-7-34",
        "title": "Return of security deposit",
        "source_url": "https://example.org/ga/44-7-34",
        "as_of_date": "2026-01-01",
    }
    row.update(overrides)
    columns = ", ".join(row)
    placeholders = ", ".join(["%s"] * len(row))
    return conn.execute(
        f"INSERT INTO authority ({columns}) VALUES ({placeholders}) RETURNING id",
        list(row.values()),
    ).fetchone()[0]


def run_cli(database_url: str, cwd) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in {"LLM_PROVIDER", "ANTHROPIC_API_KEY"}}
    env["DATABASE_URL"] = database_url
    return subprocess.run(
        [sys.executable, "-m", "lawyer_bot.db", "init"],
        cwd=cwd,  # outside the repo, so a local .env is not read
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def schema_conn(db_conn):
    apply_schema(db_conn)
    return db_conn


# --- AC5, AC6: schema behaviour against a live database ---


@pytest.mark.db
def test_schema_applies_twice(db_conn):
    apply_schema(db_conn)
    apply_schema(db_conn)
    tables = {
        row[0]
        for row in db_conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema()"
        )
    }
    assert {"authority", "piece"} <= tables


@pytest.mark.db
def test_valid_authority_and_pieces(schema_conn):
    authority_id = insert_authority(schema_conn, metadata='{"hierarchy": ["Title 44"]}')
    schema_conn.execute(
        "INSERT INTO piece (authority_id, position, text) VALUES (%s, 0, 'a'), (%s, 1, 'b')",
        [authority_id, authority_id],
    )
    as_of, metadata = schema_conn.execute(
        "SELECT as_of_date::text, metadata FROM authority WHERE id = %s", [authority_id]
    ).fetchone()
    assert as_of == "2026-01-01"
    assert metadata == {"hierarchy": ["Title 44"]}


@pytest.mark.db
def test_opinion_can_be_stored(schema_conn):
    insert_authority(
        schema_conn,
        kind="opinion",
        jurisdiction="CA",
        citation="13 Cal. 3d 804",
        title="Li v. Yellow Cab Co.",
        metadata='{"court": "Supreme Court of California", "year": 1975}',
    )


@pytest.mark.db
def test_missing_as_of_date_rejected(schema_conn):
    with pytest.raises(psycopg.errors.NotNullViolation):
        insert_authority(schema_conn, as_of_date=None)


@pytest.mark.db
@pytest.mark.parametrize("jurisdiction", ["NY", "ga", "", "Federal"])
def test_bad_jurisdiction_rejected(schema_conn, jurisdiction):
    with pytest.raises(psycopg.errors.CheckViolation):
        insert_authority(schema_conn, jurisdiction=jurisdiction)


@pytest.mark.db
@pytest.mark.parametrize("kind", ["case", "law", ""])
def test_bad_kind_rejected(schema_conn, kind):
    with pytest.raises(psycopg.errors.CheckViolation):
        insert_authority(schema_conn, kind=kind)


@pytest.mark.db
def test_duplicate_citation_rejected(schema_conn):
    insert_authority(schema_conn)
    with pytest.raises(psycopg.errors.UniqueViolation):
        insert_authority(schema_conn)


@pytest.mark.db
def test_duplicate_piece_position_rejected(schema_conn):
    authority_id = insert_authority(schema_conn)
    schema_conn.execute(
        "INSERT INTO piece (authority_id, position, text) VALUES (%s, 0, 'a')", [authority_id]
    )
    with pytest.raises(psycopg.errors.UniqueViolation):
        schema_conn.execute(
            "INSERT INTO piece (authority_id, position, text) VALUES (%s, 0, 'b')", [authority_id]
        )


@pytest.mark.db
def test_deleting_authority_deletes_pieces(schema_conn):
    authority_id = insert_authority(schema_conn)
    schema_conn.execute(
        "INSERT INTO piece (authority_id, position, text) VALUES (%s, 0, 'a'), (%s, 1, 'b')",
        [authority_id, authority_id],
    )
    schema_conn.execute("DELETE FROM authority WHERE id = %s", [authority_id])
    count = schema_conn.execute(
        "SELECT count(*) FROM piece WHERE authority_id = %s", [authority_id]
    ).fetchone()[0]
    assert count == 0


@pytest.mark.db
def test_embedding_round_trip(schema_conn):
    authority_id = insert_authority(schema_conn)
    vector = "[" + ",".join(["0.5", "1", "-2"] + ["0"] * 1021) + "]"
    schema_conn.execute(
        "INSERT INTO piece (authority_id, position, text, embedding) VALUES (%s, 0, 'a', %s)",
        [authority_id, vector],
    )
    schema_conn.execute(
        "INSERT INTO piece (authority_id, position, text) VALUES (%s, 1, 'no embedding yet')",
        [authority_id],
    )
    rows = schema_conn.execute(
        "SELECT embedding::text FROM piece WHERE authority_id = %s ORDER BY position",
        [authority_id],
    ).fetchall()
    assert rows == [(vector,), (None,)]


# --- AC7: python -m lawyer_bot.db init ---


@pytest.mark.db
def test_cli_init_applies_schema(test_schema_url, test_schema, database_url, tmp_path):
    result = run_cli(test_schema_url, tmp_path)
    assert result.returncode == 0, result.stderr
    assert "Schema applied" in result.stdout
    with psycopg.connect(database_url) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = %s",
                [test_schema],
            )
        }
    assert {"authority", "piece"} <= tables


def test_cli_init_unreachable_database(tmp_path):
    port = free_port()
    url = f"postgresql://lawyer_bot:{DB_PASSWORD}@127.0.0.1:{port}/lawyer_bot"
    result = run_cli(url, tmp_path)
    assert result.returncode != 0
    stderr = result.stderr.strip()
    assert len(stderr.splitlines()) == 1, stderr
    assert f"127.0.0.1:{port}" in stderr
    assert DB_PASSWORD not in stderr
    assert DB_PASSWORD not in result.stdout


def test_cli_init_invalid_url_does_not_echo_it(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)  # no local .env
    monkeypatch.setenv("DATABASE_URL", f"not a url {DB_PASSWORD}")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert main(["init"]) != 0
    captured = capsys.readouterr()
    assert "DATABASE_URL is not a valid connection string" in captured.err
    assert DB_PASSWORD not in captured.err + captured.out


def test_cli_init_invalid_settings(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)  # no local .env
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("DATABASE_URL", f"postgresql://u:{DB_PASSWORD}@127.0.0.1:1/x")
    assert main(["init"]) == 2
    captured = capsys.readouterr()
    assert "ANTHROPIC_API_KEY" in captured.err
    assert DB_PASSWORD not in captured.err + captured.out
