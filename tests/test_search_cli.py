"""Milestone 4 AC7, AC15, AC16: `python -m lawyer_bot.search` without a real database."""

import socket
import sys
from datetime import date

import psycopg
import pytest

from fixtures.ga_odt import FakeEmbedder
from lawyer_bot import search as cli
from lawyer_bot.retrieval import SearchResult

DB_PASSWORD = "s3cret-search-pass"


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


def result(**overrides):
    values = dict(
        piece_id=1,
        authority_id=1,
        position=0,
        text="O.C.G.A. § 44-7-34. Escrow\n\n  (a) Within one month   after",
        kind="statute",
        jurisdiction="GA",
        citation="O.C.G.A. § 44-7-34",
        title="Escrow",
        source_url="https://archive.org/details/gov.ga.ocga.2018",
        as_of_date=date(2022, 11, 1),
        case_name=None,
        court=None,
        court_level=None,
        year=None,
        score=0.0327868,
        keyword_rank=1,
        vector_rank=1,
        citation_match=False,
    )
    values.update(overrides)
    return SearchResult(**values)


class FakeConn:
    def __init__(self):
        self.read_only = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def fake_db(monkeypatch):
    """Replace connect and the search, recording what the CLI asked for."""
    calls = {}

    def fake_connect(settings):
        calls["connected"] = True
        calls["conn"] = FakeConn()
        return calls["conn"]

    def fake_search(self, conn, query, *, state, k):
        calls["search"] = (query, state, k, conn.read_only)
        self.embedder()
        return calls.get("results", [])

    monkeypatch.setattr(cli, "connect", fake_connect)
    monkeypatch.setattr(cli.Retriever, "search", fake_search)
    return calls


def run(argv, embedder=None):
    embedder = embedder or FakeEmbedder()
    return cli.main(argv, embedder_factory=lambda settings: embedder)


# --- AC15: output ---


def test_snippet_collapses_whitespace_and_cuts():
    assert cli.snippet("a\n\n  b\tc") == "a b c"
    long = "word " * 100
    cut = cli.snippet(long)
    assert cut.endswith("…") and len(cut) <= 201 and "\n" not in cut
    assert cli.snippet("x" * 200) == "x" * 200


def test_format_statute_and_opinion():
    text = cli.format_results(
        [
            result(citation_match=True),
            result(
                piece_id=2,
                kind="opinion",
                jurisdiction="federal",
                citation="1 F.4th 2",
                court="Eleventh Circuit",
                year=2019,
                score=0.01,
                text="x" * 300,
                source_url="https://www.courtlistener.com/opinion/1/x/",
            ),
        ],
        "can my  landlord\nkeep it",
        "GA",
    )
    lines = text.splitlines()
    assert lines[0] == '2 results for "can my landlord keep it" in GA (federal + GA)'
    assert lines[1] == "1. 0.0328  statute  O.C.G.A. § 44-7-34  GA  [citation match]"
    assert lines[2] == (
        "    O.C.G.A. § 44-7-34. Escrow (a) Within one month after  "
        "https://archive.org/details/gov.ga.ocga.2018"
    )
    assert lines[3] == "2. 0.0100  opinion  1 F.4th 2  Eleventh Circuit, 2019"
    assert lines[4] == "    " + "x" * 200 + "…  https://www.courtlistener.com/opinion/1/x/"
    assert len(lines) == 5


def test_opinion_without_court_or_year_shows_jurisdiction():
    line = cli.format_results([result(kind="opinion")], "q", "GA").splitlines()[1]
    assert line.endswith("opinion  O.C.G.A. § 44-7-34  GA")


def test_cli_prints_results(env, fake_db, capsys):
    fake_db["results"] = [result()]
    assert run(["security deposit", "--state", "ga", "--k", "5"]) == 0
    out = capsys.readouterr().out
    assert out.startswith('1 results for "security deposit" in GA (federal + GA)\n')
    assert "1. 0.0328  statute  O.C.G.A. § 44-7-34  GA\n" in out
    assert fake_db["search"] == ("security deposit", "GA", 5, True)


def test_default_k_is_10(env, fake_db):
    assert run(["deposit", "--state", "TX"]) == 0
    assert fake_db["search"][1:3] == ("TX", 10)


def test_no_results(env, fake_db, capsys):
    assert run(["zzz", "--state", "GA"]) == 0
    assert capsys.readouterr().out == "No results.\n"


# --- AC16: exit codes ---


@pytest.mark.parametrize(
    "argv",
    [
        ["deposit"],  # --state is required
        ["deposit", "--state", "NY"],
        ["deposit", "--state", "GA", "--k", "0"],
        ["deposit", "--state", "GA", "--k", "51"],
        ["deposit", "--state", "GA", "--k", "ten"],
        [],
    ],
)
def test_bad_arguments_exit_2(env, fake_db, argv, capsys):
    with pytest.raises(SystemExit) as exc_info:
        run(argv)
    assert exc_info.value.code == 2
    assert "connected" not in fake_db
    assert "Traceback" not in capsys.readouterr().err


@pytest.mark.parametrize("query", ["   ", "x" * 1001])
def test_query_error_exits_2_before_connecting(env, fake_db, query, capsys):
    assert run([query, "--state", "GA"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and err.count("\n") == 1
    assert "connected" not in fake_db


def test_invalid_settings_exit_2(env, fake_db, monkeypatch, capsys):
    monkeypatch.setenv("EMBEDDING_DEVICE", "tpu")
    assert run(["deposit", "--state", "GA"]) == 2
    assert capsys.readouterr().err.startswith("error: invalid settings")
    assert "connected" not in fake_db


def test_missing_extra_exits_2_before_connecting(env, fake_db, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    assert cli.main(["deposit", "--state", "GA"]) == 2
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and err.startswith("error: ")
    assert "uv sync --extra embed" in err
    assert "connected" not in fake_db


def test_dimension_mismatch_exits_2(env, fake_db, capsys):
    assert run(["deposit", "--state", "GA"], FakeEmbedder("other/model", 768)) == 2
    err = capsys.readouterr().err
    assert "768" in err and "Traceback" not in err


def test_unreachable_database_exits_1_without_password(env, capsys):
    assert run(["deposit", "--state", "GA"]) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"error: cannot connect to the database at 127.0.0.1:{env}")
    assert DB_PASSWORD not in err and "Traceback" not in err


def _failing_search(exc):
    def fake_search(self, conn, query, *, state, k):
        raise exc

    return fake_search


def test_missing_view_exits_1_with_hint(env, fake_db, monkeypatch, capsys):
    monkeypatch.setattr(
        cli.Retriever,
        "search",
        _failing_search(psycopg.errors.UndefinedTable('relation "retrievable_piece" missing')),
    )
    assert run(["deposit", "--state", "GA"]) == 1
    err = capsys.readouterr().err
    assert "run: uv run python -m lawyer_bot.db init" in err
    assert f"127.0.0.1:{env}" in err and DB_PASSWORD not in err


def test_query_failure_exits_1_with_password_redacted(env, fake_db, monkeypatch, capsys):
    monkeypatch.setattr(
        cli.Retriever,
        "search",
        _failing_search(psycopg.OperationalError(f"server closed; password {DB_PASSWORD}\nmore")),
    )
    assert run(["deposit", "--state", "GA"]) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"error: search failed at 127.0.0.1:{env}: ")
    assert DB_PASSWORD not in err and "more" not in err and err.count("\n") == 1


# --- Milestone 6 AC28 ---


@pytest.mark.parametrize("query", ["deposit\x00", "deposit \ud800"])
def test_unsupported_characters_exit_2_before_connecting(env, fake_db, query, capsys):
    assert run([query, "--state", "GA"]) == 2
    err = capsys.readouterr().err
    assert err == "error: the query contains unsupported characters\n"
    assert "connected" not in fake_db
