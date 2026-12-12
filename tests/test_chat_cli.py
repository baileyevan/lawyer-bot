"""Milestone 6 AC35, AC36: `python -m lawyer_bot.chat` driven offline."""

import socket
import subprocess
import sys
from contextlib import contextmanager

import psycopg
import pytest

from fixtures.answering import (
    DEPOSIT,
    FakeProvider,
    assessment_reply,
    deposit_results,
    direct_reply,
    point,
)
from fixtures.ga_odt import FakeEmbedder
from lawyer_bot import chat as cli
from lawyer_bot.answering import LlmError
from lawyer_bot.db import CHECK_SQL

DB_PASSWORD = "s3cret-chat-pass"
QUESTION = "How long does a landlord in Georgia have to return a security deposit?"
SITUATION = "My landlord kept my whole deposit and never gave me a list of damages."


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no local .env
    for name in ("LLM_PROVIDER", "ANTHROPIC_API_KEY", "EMBEDDING_MODEL", "EMBEDDING_DEVICE"):
        monkeypatch.delenv(name, raising=False)
    port = free_port()
    monkeypatch.setenv("DATABASE_URL", f"postgresql://u:{DB_PASSWORD}@127.0.0.1:{port}/x")
    return port


class FakeConn:
    def __init__(self, error=None):
        self.read_only = False
        self.error = error
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @contextmanager
    def transaction(self):
        yield

    def execute(self, sql, params=None):
        self.executed.append(sql)
        if self.error is not None:
            raise self.error
        return self


@pytest.fixture
def fake_db(monkeypatch):
    calls = {"searches": [], "order": []}

    def fake_connect(settings):
        calls["order"].append("connect")
        calls["conn"] = FakeConn(calls.get("conn_error"))
        return calls["conn"]

    def fake_search(self, conn, query, *, state, k):
        calls["searches"].append((query, state, k, conn.read_only))
        self.embedder()
        return deposit_results()

    monkeypatch.setattr(cli, "connect", fake_connect)
    monkeypatch.setattr(cli.Retriever, "search", fake_search)
    return calls


def script(*lines, end=EOFError):
    queue = list(lines)

    def input_fn(prompt):
        if queue:
            return queue.pop(0)
        raise end()

    return input_fn


def run(*lines, provider=None, end=EOFError, embedder=None):
    embedder = embedder or FakeEmbedder()
    return cli.main(
        [],
        embedder_factory=lambda settings: embedder,
        provider=provider or FakeProvider(),
        input_fn=script(*lines, end=end),
    )


def one_error_line(err: str) -> None:
    assert err.startswith("error: ") and err.count("\n") == 1
    assert "Traceback" not in err


# --- AC35: a whole session ---


def test_scripted_session(env, fake_db, capsys):
    provider = FakeProvider(
        direct_reply(point("The deposit comes back within one month.", "S1")),
        assessment_reply(elements=[point("The landlord held a deposit.", "S1")]),
    )
    code = run(
        "georgia",
        "/help",
        QUESTION,
        SITUATION,
        "/skip",
        "x" * 1001,
        "/quit",
        "never read",
        provider=provider,
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Legal Information, not Legal Advice" in out
    assert "Opinions are not checked for later reversal" in out
    assert "Don't type names, account numbers or other personal details; nothing is saved" in out
    assert out.index("Legal Information, not Legal Advice") < out.index("Which state are you in?")
    for command in ("/state", "/skip", "/new", "/quit"):
        assert command in out
    # Milestone 9 Amendment 1 AC16: the case rule for word-codes is in /help.
    assert "HI, OK, ME, IN, OR and OH" in out and "capitals" in out
    assert f"- The deposit comes back within one month. ({DEPOSIT}," in out
    assert "Law current as of 2022-11-01" in out
    assert "Before I give you an Issue Assessment" in out
    assert "Elements of the likely claim" in out
    assert "longer than 1,000 characters" in out
    assert len(provider.calls) == 2
    assert {(state, ro) for _, state, _, ro in fake_db["searches"]} == {("GA", True)}


@pytest.mark.parametrize("end", [EOFError, KeyboardInterrupt])
def test_eof_and_ctrl_c_exit_0(env, fake_db, end, capsys):
    assert run("GA", end=end) == 0


def test_ctrl_c_while_answering_exits_0(env, fake_db, capsys):
    assert run("GA", QUESTION, provider=FakeProvider(KeyboardInterrupt())) == 0


def test_unreachable_model_is_reported_per_turn(env, fake_db, capsys):
    provider = FakeProvider(LlmError("the answering model at http://localhost:11434 is down"))
    assert run("GA", QUESTION, QUESTION, provider=provider) == 0
    out = capsys.readouterr().out
    assert out.count("The answering model is not reachable right now.") == 2
    assert "localhost:11434" not in out


def test_output_uses_replacement_for_unencodable_characters(env, fake_db, monkeypatch):
    called = []
    monkeypatch.setattr(cli, "_use_replacement_on_unencodable_output", lambda: called.append(1))
    assert run("GA") == 0
    assert called == [1]


def test_the_table_check_runs_read_only(env, fake_db):
    assert run() == 0
    conn = fake_db["conn"]
    assert conn.read_only is True and conn.executed == [CHECK_SQL]


# --- AC36: startup failures ---


def test_unreachable_database_exits_1_without_password(env, capsys):
    assert run() == 1
    err = capsys.readouterr().err
    one_error_line(err)
    assert err.startswith(f"error: cannot connect to the database at 127.0.0.1:{env}")
    assert DB_PASSWORD not in err


def test_missing_tables_exit_1_with_hint(env, fake_db, capsys):
    fake_db["conn_error"] = psycopg.errors.UndefinedTable("relation missing")
    assert run() == 1
    err = capsys.readouterr().err.splitlines()[-1] + "\n"
    one_error_line(err)
    assert "run: uv run python -m lawyer_bot.db init" in err


def test_other_database_error_exits_1_redacted(env, fake_db, capsys):
    fake_db["conn_error"] = psycopg.OperationalError(f"boom {DB_PASSWORD}\nmore")
    assert run() == 1
    err = capsys.readouterr().err
    one_error_line(err)
    assert DB_PASSWORD not in err


def test_bad_settings_exit_2(env, fake_db, monkeypatch, capsys):
    monkeypatch.setenv("EMBEDDING_DEVICE", "tpu")
    assert run() == 2
    one_error_line(capsys.readouterr().err)
    assert fake_db["order"] == []


def test_missing_anthropic_key_exits_2(env, fake_db, monkeypatch, capsys):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert cli.main([], embedder_factory=lambda s: FakeEmbedder(), input_fn=script()) == 2
    err = capsys.readouterr().err
    one_error_line(err)
    assert "ANTHROPIC_API_KEY" in err
    assert fake_db["order"] == []


def test_missing_embed_extra_exits_2_before_connecting(env, fake_db, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    assert cli.main([], provider=FakeProvider(), input_fn=script()) == 2
    err = capsys.readouterr().err
    one_error_line(err)
    assert "uv sync --extra embed" in err
    assert fake_db["order"] == []


def test_dimension_mismatch_exits_2(env, fake_db, capsys):
    assert run(embedder=FakeEmbedder("other/model", 768)) == 2
    err = capsys.readouterr().err.splitlines()[-1]
    assert err.startswith("error: ") and "768" in err


def test_unreachable_ollama_is_not_a_startup_failure(env, fake_db, monkeypatch):
    # The default provider is built but never called before the first question.
    monkeypatch.setenv("OLLAMA_BASE_URL", f"http://127.0.0.1:{free_port()}")
    assert cli.main([], embedder_factory=lambda s: FakeEmbedder(), input_fn=script()) == 0


def test_help_imports_no_model_library():
    script_text = (
        "import sys\n"
        "from lawyer_bot.chat import main\n"
        "try:\n"
        "    main(['--help'])\n"
        "except SystemExit:\n"
        "    pass\n"
        "print([m for m in ('sentence_transformers', 'torch') if m in sys.modules], "
        "file=sys.stderr)"
    )
    result = subprocess.run(
        [sys.executable, "-c", script_text], capture_output=True, text=True, check=True
    )
    assert "usage:" in result.stdout
    assert result.stderr.strip() == "[]"
