"""Milestone 5 AC5, AC14-AC16: `python -m lawyer_bot.evaluation` without a real database."""

import json
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import psycopg
import pytest

from fixtures.answering import DEPOSIT_TEXT
from fixtures.evaluation import PIECE_TEXT, corpus, search_result
from fixtures.ga_odt import FakeEmbedder
from lawyer_bot.embedding import EmbeddingSetupError
from lawyer_bot.evaluation import __main__ as cli

ROOT = Path(__file__).resolve().parent.parent
DB_PASSWORD = "s3cret-eval-pass"
DEPOSIT = "O.C.G.A. § 44-7-34"
INJURY = "O.C.G.A. § 9-3-33"
REPAIRS = "O.C.G.A. § 44-7-13"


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
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    return port


class FakeConn:
    def __init__(self):
        self.read_only = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def fake_db(monkeypatch):
    """Replace connect, the Corpus index and the search, recording what the CLI did."""
    calls = {"searches": [], "order": []}

    def fake_connect(settings):
        calls["order"].append("connect")
        calls["conn"] = FakeConn()
        return calls["conn"]

    def fake_index(conn):
        calls["order"].append("index")
        calls["index_read_only"] = conn.read_only
        return calls.get(
            "corpus",
            corpus((1, "statute", DEPOSIT), (2, "statute", INJURY), (3, "statute", REPAIRS)),
        )

    def fake_search(self, conn, query, *, state, k):
        calls["searches"].append((query, state, k, conn.read_only))
        self.embedder()
        return calls.get("results", [search_result(2, INJURY), search_result(1, DEPOSIT)])

    def fake_require_extra():
        calls["order"].append("require_extra")

    monkeypatch.setattr(cli, "connect", fake_connect)
    monkeypatch.setattr(cli, "load_corpus_index", fake_index)
    monkeypatch.setattr(cli.Retriever, "search", fake_search)
    monkeypatch.setattr(cli, "require_extra", fake_require_extra)
    return calls


def run(argv, embedder=None):
    embedder = embedder or FakeEmbedder()
    return cli.main(argv, embedder_factory=lambda settings: embedder)


def one_error_line(err: str) -> None:
    assert err.startswith("error: ") and err.count("\n") == 1
    assert "Traceback" not in err


BROKEN = """
[[question]]
id = "GA-LT-01"
state = "GA"
practice_area = "landlord_tenant"
question_type = "direct"
question = "Deposit?"
"""


# --- AC5: validate ---


def test_validate_real_file(capsys):
    assert cli.main(["validate"]) == 0
    out = capsys.readouterr().out
    assert "66 questions: 60 in scope, 6 out of scope" in out
    assert "GA     personal_injury" in out
    assert "direct  intake  issue_assessment  total" in out
    assert "out of scope: 6 (GA 2, CA 2, TX 2)" in out
    assert "landmark: " in out
    assert "needs_review: 7" in out
    assert "  GA-PI-04  268 Ga. 735 (Robinson v. Kroger Co.)  Landmark" in out


def test_validate_needs_no_database_or_model(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    def no_connect(settings):
        raise AssertionError("validate must not connect")

    monkeypatch.setattr(cli, "connect", no_connect)
    assert cli.main(["validate"]) == 0


def test_validate_broken_file_exits_2(tmp_path, capsys):
    path = tmp_path / "set.toml"
    path.write_text(BROKEN, encoding="utf-8")
    assert cli.main(["validate", "--file", str(path)]) == 2
    captured = capsys.readouterr()
    one_error_line(captured.err)
    assert "GA-LT-01" in captured.err and "expected" in captured.err
    assert captured.out == ""


def test_validate_missing_file_exits_2(tmp_path, capsys):
    assert cli.main(["validate", "--file", str(tmp_path / "nope.toml")]) == 2
    one_error_line(capsys.readouterr().err)


# --- AC14: run, order and exit codes ---


def test_run_order_questions_extra_connect_index(env, fake_db, monkeypatch, capsys):
    # The default factory path: require_extra() runs, then the (fake) model is built.
    monkeypatch.setattr(cli, "get_embedder", lambda settings: FakeEmbedder())
    assert cli.main(["run", "--state", "GA", "--no-save"]) == 0
    assert fake_db["order"] == ["require_extra", "connect", "index"]
    assert fake_db["searches"]


def test_bad_question_set_exits_2_before_anything(env, fake_db, tmp_path, capsys):
    path = tmp_path / "set.toml"
    path.write_text(BROKEN, encoding="utf-8")
    assert run(["run", "--file", str(path)]) == 2
    one_error_line(capsys.readouterr().err)
    assert fake_db["order"] == []


def test_missing_extra_exits_2_before_connecting(env, fake_db, monkeypatch, capsys):
    def missing():
        raise EmbeddingSetupError(
            "sentence-transformers is not installed; "
            "install the embedding model's dependencies with: uv sync --extra embed"
        )

    monkeypatch.setattr(cli, "require_extra", missing)
    assert cli.main(["run", "--no-save"]) == 2
    err = capsys.readouterr().err
    one_error_line(err)
    assert "uv sync --extra embed" in err
    assert fake_db["order"] == []


def test_unreachable_database_exits_1_without_password(env, capsys):
    assert run(["run", "--no-save"]) == 1
    err = capsys.readouterr().err
    one_error_line(err)
    assert err.startswith(f"error: cannot connect to the database at 127.0.0.1:{env}")
    assert DB_PASSWORD not in err


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--k", "0"],
        ["run", "--k", "51"],
        ["run", "--k", "ten"],
        ["run", "--state", "NY"],
        ["walk"],
        [],
    ],
)
def test_bad_arguments_exit_2(env, fake_db, argv, capsys):
    with pytest.raises(SystemExit) as exc_info:
        run(argv)
    assert exc_info.value.code == 2
    assert fake_db["order"] == []
    assert "Traceback" not in capsys.readouterr().err


def test_dimension_mismatch_exits_2(env, fake_db, capsys):
    assert run(["run", "--state", "GA", "--no-save"], FakeEmbedder("other/model", 768)) == 2
    err = capsys.readouterr().err
    one_error_line(err)
    assert "768" in err


def test_query_failure_exits_1_with_password_redacted(env, fake_db, monkeypatch, capsys):
    def failing(self, conn, query, *, state, k):
        raise psycopg.OperationalError(f"server closed; password {DB_PASSWORD}\nmore")

    monkeypatch.setattr(cli.Retriever, "search", failing)
    assert run(["run", "--state", "GA", "--no-save"]) == 1
    err = capsys.readouterr().err
    one_error_line(err)
    assert err.startswith(f"error: evaluation failed at 127.0.0.1:{env}: ")
    assert DB_PASSWORD not in err and "more" not in err


def test_missing_tables_exit_1_with_hint(env, fake_db, monkeypatch, capsys):
    def no_table(conn):
        raise psycopg.errors.UndefinedTable('relation "authority" does not exist')

    monkeypatch.setattr(cli, "load_corpus_index", no_table)
    assert run(["run", "--no-save"]) == 1
    err = capsys.readouterr().err
    one_error_line(err)
    assert "run: uv run python -m lawyer_bot.db init" in err


def test_help_imports_no_model_library():
    script = (
        "import sys\n"
        "from lawyer_bot.evaluation.__main__ import main\n"
        "for argv in (['--help'], ['run', '--help'], ['validate', '--help']):\n"
        "    try:\n"
        "        main(argv)\n"
        "    except SystemExit:\n"
        "        pass\n"
        "print([m for m in ('sentence_transformers', 'torch') if m in sys.modules], "
        "file=sys.stderr)"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert "usage:" in result.stdout
    assert result.stderr.strip() == "[]"


# --- AC15, AC16: report and saved results ---


def test_full_run_prints_report_and_saves(env, fake_db, tmp_path, capsys):
    out_dir = tmp_path / "out"
    assert run(["run", "--state", "GA", "--k", "5", "--out", str(out_dir)]) == 0
    out = capsys.readouterr().out

    # searched only GA questions, read-only, with k
    assert fake_db["searches"]
    assert {(state, k, ro) for _, state, k, ro in fake_db["searches"]} == {("GA", 5, True)}
    assert fake_db["index_read_only"] is True

    assert "As-of Dates of the Authorities seen: 2022-11-01" in out
    assert "k: 5" in out
    assert "state filter: GA" in out
    assert "answer metrics: not available (run with --answers)" in out
    assert "overall" in out and "state GA" in out and "type issue_assessment" in out
    assert "hit@5" in out and "recall@5" in out and "MRR" in out
    assert "Misses: 1 available expected Authorities not in the top k" in out
    assert f"GA-LT-03  expected: {REPAIRS}  top 3: {INJURY}; {DEPOSIT}" in out
    assert "Not loaded:" in out
    assert "GA-PI-04  opinion  Robinson v. Kroger Co., 268 Ga. 735  [landmark]" in out
    assert PIECE_TEXT not in out

    run_dirs = list(out_dir.iterdir())
    assert len(run_dirs) == 1
    assert len(run_dirs[0].name) == len("20261210-121700")
    assert sorted(p.name for p in run_dirs[0].iterdir()) == ["results.json", "summary.md"]
    assert f"Results saved to {run_dirs[0]}" in out

    raw = (run_dirs[0] / "results.json").read_text(encoding="utf-8")
    assert PIECE_TEXT not in raw and DB_PASSWORD not in raw
    data = json.loads(raw)
    assert data["run"]["k"] == 5 and data["run"]["state_filter"] == "GA"
    assert data["run"]["as_of_dates"] == ["2022-11-01"]
    assert "git_commit" in data["run"]
    assert {q["id"][:2] for q in data["questions"]} == {"GA"}
    first = next(q for q in data["questions"] if q["id"] == "GA-LT-01")
    assert first["evaluated"] is True
    assert first["expected"][0]["status"] == "available" and first["expected"][0]["rank"] == 2
    assert first["retrieved"][0] == {
        "rank": 1,
        "authority_id": 2,
        "piece_id": 200,
        "kind": "statute",
        "citation": INJURY,
    }
    assert data["aggregates"]["overall"]["questions"] == 20
    assert any(item["landmark"] for item in data["not_loaded"])

    summary = (run_dirs[0] / "summary.md").read_text(encoding="utf-8")
    assert PIECE_TEXT not in summary
    assert "| group | questions | evaluated | not evaluable | hit@1 | hit@5 | hit@5 |" in summary
    assert "## Not loaded" in summary and "| GA-PI-04 | opinion |" in summary


def test_default_output_is_under_data_eval(env, fake_db, tmp_path, capsys):
    assert run(["run", "--state", "TX"]) == 0
    run_dirs = list((tmp_path / "data" / "eval").iterdir())
    assert len(run_dirs) == 1 and (run_dirs[0] / "results.json").is_file()
    # No TX Authority is loaded: nothing is searched and every group shows n/a.
    assert fake_db["searches"] == []
    overall = next(
        line for line in capsys.readouterr().out.splitlines() if line.startswith("overall")
    )
    assert overall.split() == ["overall", "20", "0", "20", "n/a", "n/a", "n/a", "n/a", "n/a"]


def test_no_save_writes_nothing(env, fake_db, tmp_path, capsys):
    out_dir = tmp_path / "out"
    assert run(["run", "--state", "GA", "--no-save", "--out", str(out_dir)]) == 0
    assert not out_dir.exists()
    assert not (tmp_path / "data").exists()
    assert "Results saved" not in capsys.readouterr().out


def test_unwritable_out_exits_2(env, fake_db, tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    assert run(["run", "--state", "GA", "--out", str(blocker)]) == 2
    one_error_line(capsys.readouterr().err)


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_saved_results_are_git_ignored():
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", "data/eval/x/results.json"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0


# --- Milestone 6 AC31, AC34: --answers and the question file name ---


def answering_results():
    return [
        search_result(2, INJURY, keyword_rank=1),
        search_result(1, DEPOSIT, keyword_rank=2, text=DEPOSIT_TEXT),
    ]


def test_answers_flag_reports_answer_metrics(env, fake_db, capsys):
    from fixtures.answering import DEPOSIT_POINT, FakeProvider, direct_reply, point

    fake_db["results"] = answering_results()
    provider = FakeProvider(direct_reply(point(DEPOSIT_POINT, "S2")))
    embedder = FakeEmbedder()
    code = cli.main(
        ["run", "--state", "GA", "--no-save", "--answers"],
        embedder_factory=lambda settings: embedder,
        provider=provider,
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Answer metrics" in out and "answer metrics: not available" not in out
    assert "answer errors: 0" in out
    assert provider.calls  # the model was asked
    # answers search through the same read-only connection
    assert {ro for *_, ro in fake_db["searches"]} == {True}
    assert "within one month" not in out  # answer text is never printed
    assert re.search(r"citation_grounded\s+1\.000 \(\d+/\d+\)", out)  # grounded and cited


def test_without_answers_the_model_is_never_built(env, fake_db, monkeypatch, capsys):
    def no_provider(settings):
        raise AssertionError("no provider without --answers")

    monkeypatch.setattr(cli, "get_provider", no_provider)
    assert run(["run", "--state", "GA", "--no-save"]) == 0
    assert "answer metrics: not available (run with --answers)" in capsys.readouterr().out


def test_answers_with_anthropic_and_no_key_exits_2_before_connecting(
    env, fake_db, monkeypatch, capsys
):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert run(["run", "--answers", "--no-save"]) == 2
    err = capsys.readouterr().err
    one_error_line(err)
    assert "ANTHROPIC_API_KEY" in err
    assert fake_db["order"] == []


def test_unreachable_model_does_not_abort_the_run(env, fake_db, capsys):
    from fixtures.answering import FakeProvider
    from lawyer_bot.answering import LlmError

    fake_db["results"] = answering_results()
    provider = FakeProvider(LlmError("the answering model at http://localhost:11434 is down"))
    code = cli.main(
        ["run", "--state", "GA", "--no-save", "--answers"],
        embedder_factory=lambda settings: FakeEmbedder(),
        provider=provider,
    )
    assert code == 0
    out = capsys.readouterr().out
    # Intake and out-of-scope questions need no model, so only the rest are errors.
    errors = int(re.search(r"answer errors: (\d+)", out).group(1))
    assert errors > 0
    assert "LlmError" in out


def test_question_file_is_saved_by_name_only(env, fake_db, tmp_path, capsys):
    folder = tmp_path / "private-folder-xyz"
    folder.mkdir()
    path = folder / "my_set.toml"
    packaged = ROOT / "src" / "lawyer_bot" / "evaluation" / "test_set.toml"
    path.write_text(packaged.read_text(encoding="utf-8"), encoding="utf-8")
    out_dir = tmp_path / "out"
    assert run(["run", "--state", "GA", "--file", str(path.resolve()), "--out", str(out_dir)]) == 0
    run_dir = next(out_dir.iterdir())
    for name in ("results.json", "summary.md"):
        saved = (run_dir / name).read_text(encoding="utf-8")
        assert "private-folder-xyz" not in saved
        assert "my_set.toml" in saved
    data = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert data["run"]["question_file"] == "my_set.toml"


def test_run_info_drops_folders_of_either_separator():
    from datetime import UTC, datetime

    from lawyer_bot.evaluation import RunInfo

    for path in ("C:\\Users\\me\\set.toml", "/home/me/set.toml", "set.toml"):
        assert RunInfo(datetime.now(UTC), path).question_file_name == "set.toml"
