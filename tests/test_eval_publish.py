"""Milestone 8 AC14-AC18: `run --publish`, the published block and the Corpus scope.

All offline: a fake report, fake rows and the fake database harness of test_eval_cli.py.
"""

import json
import os
import socket
import stat
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from fixtures.answering import DEPOSIT_POINT, DEPOSIT_TEXT, FakeProvider, direct_reply, point
from fixtures.evaluation import PIECE_TEXT, FakeSearch, corpus, expected, question, search_result
from fixtures.ga_odt import FakeEmbedder
from lawyer_bot.evaluation import (
    PublishError,
    RunInfo,
    ScopeRow,
    evaluate,
    load_corpus_scope,
    publish,
    to_json,
    to_markdown,
    to_published_markdown,
)
from lawyer_bot.evaluation import __main__ as cli
from lawyer_bot.evaluation import report as report_module
from lawyer_bot.evaluation.corpus import CORPUS_SCOPE_SQL
from lawyer_bot.evaluation.report import (
    BEGIN_MARKER,
    END_MARKER,
    PUBLISHED_CAVEAT,
    check_publish_target,
)
from lawyer_bot.evaluation.runner import ANSWER_METRICS, Ratio

DEPOSIT = "O.C.G.A. § 44-7-34"
INJURY = "O.C.G.A. § 9-3-33"
REPAIRS = "O.C.G.A. § 44-7-13"
DB_PASSWORD = "s3cret-publish-pass"
API_KEY = "sk-ant-test-NOT-A-REAL-KEY-publish"
QUESTION_TEXT = "QUESTION-TEXT-MARKER-7f3a"
FOLDER = "private-folder-MARKER-91c2"
GA_STATUTES = ScopeRow("GA", "statute", 485, date(2022, 11, 1), date(2022, 11, 1))


def started(hour: int = 12) -> datetime:
    return datetime(2026, 12, 10, hour, 0, tzinfo=UTC)


def info(**extra) -> RunInfo:
    values = dict(
        started_at=started(),
        question_file="test_set.toml",
        git_commit="abcdef1234567890",
        embedding_model="BAAI/bge-m3",
    )
    values.update(extra)
    return RunInfo(**values)


def small_report(text: str | None = None):
    """Two GA questions (one found, one not loaded) and one CA question."""
    questions = [
        question("GA-LT-01", expected(DEPOSIT), text=text),
        question("GA-LT-02", expected("O.C.G.A. § 1-1-1")),
        question("CA-LT-01", expected("Cal. Civ. Code § 1950.5", jurisdiction="CA")),
    ]
    search = FakeSearch({(text or "question GA-LT-01"): [search_result(1, DEPOSIT)]})
    return evaluate(questions, search, corpus((1, "statute", DEPOSIT)), k=10)


# --- AC15: the block's contents ---


def test_block_without_answers():
    block = to_published_markdown(small_report(), info(), [GA_STATUTES])
    for line in (
        "- Run date: 2026-12-10 (UTC)",
        "- Commit: `abcdef1`",
        "- Question file: test_set.toml",
        "- State filter: all",
        "- k: 10",
        "- Embedding model: `BAAI/bge-m3`",
        "- Answering model: not run in this refresh",
        "| Jurisdiction | kind | Authorities | As-of Date |",
        "| GA | statute | 485 | 2022-11-01 |",
        "| group | evaluated / questions | hit@1 | hit@5 | hit@10 | recall@10 | MRR |",
        "| overall | 1 / 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |",
        "| state GA | 1 / 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |",
        "| state CA | 0 / 1 | n/a | n/a | n/a | n/a | n/a |",
        "Answer metrics: not run in this refresh.",
        "Not loaded: 2 expected Authorities the Corpus cannot return.",
        PUBLISHED_CAVEAT,
    ):
        assert line in block.splitlines(), line
    assert "n/a means no question in the group was evaluated" in block
    nothing = next(line for line in block.splitlines() if line.startswith("Nothing loaded yet"))
    assert "GA statute" not in nothing
    for gap in ("GA opinion", "CA statute", "TX opinion", "federal regulation"):
        assert gap in nothing
    assert BEGIN_MARKER not in block and END_MARKER not in block
    assert block.endswith("\n")


def test_block_with_answers_shows_provider_model_and_ratios():
    report = replace(
        small_report(),
        answer_metrics={name: Ratio(13, 19) for name in ANSWER_METRICS},
        answer_errors=1,
    )
    block = to_published_markdown(report, info(answering_model="ollama:qwen2:7b"), [])
    assert "- Answering model: `ollama:qwen2:7b`" in block
    assert "not run in this refresh" not in block
    assert "| expected_cited | 0.684 (13/19) |" in block
    assert "Answer errors: 1 (left out of every answer metric)." in block
    assert "The Corpus is empty." in block


def test_run_date_is_utc_and_scope_dates_show_a_range():
    evening_in_new_york = datetime(2026, 12, 10, 20, 0, tzinfo=timezone(timedelta(hours=-5)))
    rows = [ScopeRow("CA", "opinion", 12, date(2025, 6, 30), date(2026, 9, 30))]
    block = to_published_markdown(small_report(), info(started_at=evening_in_new_york), rows)
    assert "- Run date: 2026-12-11 (UTC)" in block
    assert "| CA | opinion | 12 | 2025-06-30 to 2026-09-30 |" in block


@pytest.mark.parametrize(
    ("model", "shown"),
    [
        ("BAAI/bge-m3", "BAAI/bge-m3"),
        (f"C:\\{FOLDER}\\bge-m3", "bge-m3"),
        (f"/home/{FOLDER}/bge-m3", "bge-m3"),
        (f"./{FOLDER}/bge-m3", "bge-m3"),
        (f"D:/{FOLDER}/bge-m3", "bge-m3"),
    ],
)
def test_a_local_model_folder_is_never_published(model, shown):
    block = to_published_markdown(small_report(), info(embedding_model=model), [])
    assert f"- Embedding model: `{shown}`" in block
    assert FOLDER not in block


# --- AC17: nothing private leaks ---


def test_block_holds_no_question_text_paths_or_settings():
    report = small_report(text=QUESTION_TEXT)
    run_info = info(question_file=f"C:\\Users\\someone\\{FOLDER}\\my_set.toml")
    block = to_published_markdown(report, run_info, [GA_STATUTES])
    assert "- Question file: my_set.toml" in block
    for leaked in (QUESTION_TEXT, FOLDER, "someone", PIECE_TEXT, "GA-LT-01"):
        assert leaked not in block, leaked


# --- AC14: the marker replace ---


def marked(head: str, inside: str, tail: str, newline: str = "\n") -> bytes:
    text = f"{head}{BEGIN_MARKER}{newline}{inside}{newline}{END_MARKER}{tail}"
    return text.encode("utf-8")


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_publish_replaces_only_the_block(tmp_path, newline):
    head = f"# Results{newline}{newline}Intro with § and é.{newline}{newline}"
    tail = f"{newline}{newline}## Hand-written{newline}Kept as is.{newline}"
    path = tmp_path / "results.md"
    path.write_bytes(marked(head, "old block", tail, newline))

    publish(path, "new block\n")

    data = path.read_bytes()
    assert data.startswith((head + BEGIN_MARKER).encode("utf-8"))
    assert data.endswith((END_MARKER + tail).encode("utf-8"))
    assert b"old block" not in data and b"new block" in data
    assert f"new block{newline}".encode() in data
    publish(path, "new block\n")  # a second refresh changes nothing
    assert path.read_bytes() == data
    assert sorted(p.name for p in tmp_path.iterdir()) == ["results.md"]  # no temp file left


def test_publish_creates_a_missing_file(tmp_path):
    path = tmp_path / "new.md"
    publish(path, "block\n")
    assert path.read_text(encoding="utf-8") == (
        f"# Evaluation results\n\n{BEGIN_MARKER}\n\nblock\n\n{END_MARKER}\n"
    )


BAD_MARKERS = {
    "none": "# Notes\n\nNo markers here.\n",
    "begin only": f"{BEGIN_MARKER}\nx\n",
    "end only": f"x\n{END_MARKER}\n",
    "reversed": f"{END_MARKER}\nx\n{BEGIN_MARKER}\n",
    "two begins": f"{BEGIN_MARKER}\n{BEGIN_MARKER}\nx\n{END_MARKER}\n",
    "two pairs": f"{BEGIN_MARKER}\na\n{END_MARKER}\n{BEGIN_MARKER}\nb\n{END_MARKER}\n",
}


@pytest.mark.parametrize("content", BAD_MARKERS.values(), ids=BAD_MARKERS.keys())
def test_publish_refuses_a_file_without_one_marker_pair(tmp_path, content):
    path = tmp_path / "notes.md"
    path.write_bytes(content.encode("utf-8"))
    with pytest.raises(PublishError, match=r"^notes\.md has no generated-results markers$"):
        publish(path, "block\n")
    assert path.read_bytes() == content.encode("utf-8")


def test_publish_refuses_a_file_that_is_not_utf8(tmp_path):
    path = tmp_path / "binary.md"
    path.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(PublishError, match="not UTF-8"):
        publish(path, "block\n")
    assert path.read_bytes() == b"\xff\xfe\x00"


def test_check_publish_target_refuses_a_missing_folder(tmp_path):
    folder = tmp_path / "missing-folder"
    with pytest.raises(FileNotFoundError) as caught:
        check_publish_target(folder / "results.md")
    assert caught.value.strerror == f"folder {folder} does not exist"
    assert not folder.exists()


def test_check_publish_target_refuses_a_parent_that_is_a_file(tmp_path):
    parent = tmp_path / "a-file"
    parent.write_bytes(b"x")
    with pytest.raises(NotADirectoryError) as caught:
        check_publish_target(parent / "results.md")
    assert caught.value.strerror == f"{parent} is not a folder"
    assert parent.read_bytes() == b"x"


def test_check_publish_target_names_a_grandparent_that_is_a_file(tmp_path):
    a_file = tmp_path / "file.md"
    a_file.write_bytes(b"x")
    with pytest.raises(NotADirectoryError) as caught:
        check_publish_target(a_file / "sub" / "out.md")
    assert caught.value.strerror == f"{a_file} is not a folder"
    assert a_file.read_bytes() == b"x"


def test_check_publish_target_missing_folders_under_a_folder_do_not_exist(tmp_path):
    folder = tmp_path / "missing" / "deeper"
    with pytest.raises(FileNotFoundError) as caught:
        check_publish_target(folder / "out.md")
    assert caught.value.strerror == f"folder {folder} does not exist"


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes only")
def test_published_file_is_readable_by_all(tmp_path):
    path = tmp_path / "results.md"
    publish(path, "block\n")
    assert stat.S_IMODE(path.stat().st_mode) == 0o644


def test_publish_sets_the_temp_file_mode_before_the_replace(tmp_path, monkeypatch):
    calls = []
    real_chmod = report_module.os.chmod
    real_replace = report_module.os.replace

    def chmod_spy(name, mode):
        calls.append(("chmod", Path(name), mode))
        real_chmod(name, mode)

    def replace_spy(src, dst):
        calls.append(("replace", Path(src), None))
        real_replace(src, dst)

    monkeypatch.setattr(report_module.os, "chmod", chmod_spy)
    monkeypatch.setattr(report_module.os, "replace", replace_spy)
    publish(tmp_path / "results.md", "block\n")
    assert [c[0] for c in calls] == ["chmod", "replace"]
    assert calls[0][1] == calls[1][1] and calls[0][2] == 0o644


def test_check_publish_target_allows_a_missing_file_in_an_existing_folder(tmp_path):
    check_publish_target(tmp_path / "new.md")  # no error
    assert list(tmp_path.iterdir()) == []


def test_publish_leaves_a_file_with_the_old_temp_name_alone(tmp_path):
    path = tmp_path / "results.md"
    path.write_bytes(marked("# R\n\n", "old", "\n"))
    old_temp = tmp_path / ".results.md.tmp"
    old_temp.write_bytes(b"not mine")
    publish(path, "new block\n")
    assert old_temp.read_bytes() == b"not mine"
    assert b"new block" in path.read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir()) == [".results.md.tmp", "results.md"]


def test_publish_uses_a_different_temp_name_each_time(tmp_path, monkeypatch):
    sources = []
    real_replace = report_module.os.replace

    def spy(src, dst):
        sources.append(Path(src))
        real_replace(src, dst)

    monkeypatch.setattr(report_module.os, "replace", spy)
    path = tmp_path / "results.md"
    publish(path, "one\n")
    publish(path, "two\n")
    assert len(sources) == 2 and sources[0] != sources[1]
    for source in sources:
        assert source.parent == tmp_path
        assert source.name.startswith(".results.md.") and source.name.endswith(".tmp")
        assert source.name != ".results.md.tmp"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["results.md"]


def test_a_failed_replace_keeps_the_file_and_leaves_no_temp_file(tmp_path, monkeypatch):
    path = tmp_path / "results.md"
    original = marked("# R\n\n", "old", "\n")
    path.write_bytes(original)

    def fail(src, dst):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(report_module.os, "replace", fail)
    with pytest.raises(PermissionError):
        publish(path, "new block\n")
    assert path.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["results.md"]


def test_a_failed_write_leaves_no_temp_file(tmp_path, monkeypatch):
    path = tmp_path / "results.md"
    original = marked("# R\n\n", "old", "\n")
    path.write_bytes(original)
    real_fdopen = report_module.os.fdopen

    class FailingFile:
        def __init__(self, fd, mode):
            self.file = real_fdopen(fd, mode)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.file.close()
            return False

        def write(self, data):
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(report_module.os, "fdopen", FailingFile)
    with pytest.raises(OSError, match="No space left"):
        publish(path, "new block\n")
    assert path.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["results.md"]


# --- AC18: RunInfo's model fields in results.json and summary.md ---


def test_run_info_models_are_saved():
    report = small_report()
    data = to_json(report, info(answering_model="anthropic:claude-haiku-5-5"))
    assert data["run"]["embedding_model"] == "BAAI/bge-m3"
    assert data["run"]["answering_model"] == "anthropic:claude-haiku-5-5"
    summary = to_markdown(report, info(answering_model="anthropic:claude-haiku-5-5"))
    assert "- Embedding model: `BAAI/bge-m3`" in summary
    assert "- Answering model: `anthropic:claude-haiku-5-5`" in summary


def test_run_info_without_models_still_works():
    report = small_report()
    bare = RunInfo(started(), "test_set.toml")
    data = to_json(report, bare)
    assert data["run"]["embedding_model"] is None and data["run"]["answering_model"] is None
    assert "model" not in to_markdown(report, bare).lower()
    assert to_json(report)["run"]["embedding_model"] is None


# --- AC16: the Corpus scope query ---


class RowsConn:
    def __init__(self, rows):
        self.rows = rows
        self.queries: list[tuple] = []

    def execute(self, sql, *params):
        self.queries.append((sql, params))
        return self

    def fetchall(self):
        return self.rows


def test_corpus_scope_query_is_one_constant_select():
    assert CORPUS_SCOPE_SQL == (
        "SELECT jurisdiction, kind, count(*), min(as_of_date), max(as_of_date) "
        "FROM authority GROUP BY 1, 2 ORDER BY 1, 2"
    )


def test_load_corpus_scope_maps_rows():
    conn = RowsConn(
        [
            ("GA", "statute", 485, date(2022, 11, 1), date(2022, 11, 1)),
            ("federal", "opinion", 3, date(2026, 9, 30), date(2026, 9, 30)),
        ]
    )
    assert load_corpus_scope(conn) == (
        GA_STATUTES,
        ScopeRow("federal", "opinion", 3, date(2026, 9, 30), date(2026, 9, 30)),
    )
    assert conn.queries == [(CORPUS_SCOPE_SQL, ())]


def test_load_corpus_scope_of_an_empty_corpus():
    assert load_corpus_scope(RowsConn([])) == ()


# --- AC14: the CLI ---


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no local .env
    for name in ("LLM_PROVIDER", "EMBEDDING_MODEL", "EMBEDDING_DEVICE", "OLLAMA_MODEL"):
        monkeypatch.delenv(name, raising=False)
    port = free_port()
    monkeypatch.setenv("DATABASE_URL", f"postgresql://u:{DB_PASSWORD}@127.0.0.1:{port}/x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", API_KEY)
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
    calls = {"order": [], "searches": []}

    def fake_connect(settings):
        calls["order"].append("connect")
        calls["conn"] = FakeConn()
        return calls["conn"]

    def fake_index(conn):
        calls["order"].append("index")
        return corpus((1, "statute", DEPOSIT), (2, "statute", INJURY), (3, "statute", REPAIRS))

    def fake_scope(conn):
        calls["order"].append("scope")
        calls["scope_read_only"] = conn.read_only
        calls["scope_conn"] = conn
        return (ScopeRow("GA", "statute", 3, date(2022, 11, 1), date(2022, 11, 1)),)

    def fake_search(self, conn, query, *, state, k):
        calls["searches"].append(conn)
        self.embedder()
        return [
            search_result(2, INJURY, keyword_rank=1),
            search_result(1, DEPOSIT, keyword_rank=2, text=DEPOSIT_TEXT),
        ]

    monkeypatch.setattr(cli, "connect", fake_connect)
    monkeypatch.setattr(cli, "load_corpus_index", fake_index)
    monkeypatch.setattr(cli, "load_corpus_scope", fake_scope)
    monkeypatch.setattr(cli.Retriever, "search", fake_search)
    monkeypatch.setattr(cli, "require_extra", lambda: None)
    return calls


def run(argv, **kw):
    return cli.main(argv, embedder_factory=lambda settings: FakeEmbedder(), **kw)


def marked_file(path: Path) -> bytes:
    data = marked("# Results\n\nIntro.\n\n", "old", "\n\n## Milestone 6\n\nKept.\n")
    path.write_bytes(data)
    return data


def test_run_publish_fills_the_block(env, fake_db, tmp_path, capsys):
    path = tmp_path / "eval-results.md"
    marked_file(path)
    assert run(["run", "--state", "GA", "--no-save", "--publish", str(path)]) == 0
    assert fake_db["order"] == ["connect", "index", "scope"]
    assert fake_db["scope_read_only"] is True
    assert all(conn is fake_db["scope_conn"] for conn in fake_db["searches"])  # one connection
    text = path.read_text(encoding="utf-8")
    assert text.startswith(f"# Results\n\nIntro.\n\n{BEGIN_MARKER}\n")
    assert text.endswith(f"{END_MARKER}\n\n## Milestone 6\n\nKept.\n")
    assert "\nold\n" not in text
    assert "- State filter: GA" in text and "- k: 10" in text
    assert "| GA | statute | 3 | 2022-11-01 |" in text
    assert "- Answering model: not run in this refresh" in text
    assert "| state GA | " in text
    assert f"Results published to {path}" in capsys.readouterr().out
    assert not (tmp_path / "data").exists()  # --no-save still holds


def test_run_publish_creates_the_file_and_also_saves(env, fake_db, tmp_path, capsys):
    path = tmp_path / "new.md"
    assert run(["run", "--state", "GA", "--publish", str(path)]) == 0
    assert path.read_text(encoding="utf-8").startswith(f"# Evaluation results\n\n{BEGIN_MARKER}")
    assert list((tmp_path / "data" / "eval").iterdir())  # saved as well


def test_run_without_publish_reads_no_scope(env, fake_db, capsys):
    assert run(["run", "--state", "GA", "--no-save"]) == 0
    assert "scope" not in fake_db["order"]
    assert "published" not in capsys.readouterr().out


@pytest.mark.parametrize("content", BAD_MARKERS.values(), ids=BAD_MARKERS.keys())
def test_run_publish_without_markers_exits_2_before_the_run(
    env, fake_db, tmp_path, capsys, content
):
    path = tmp_path / "notes.md"
    path.write_bytes(content.encode("utf-8"))
    assert run(["run", "--state", "GA", "--no-save", "--publish", str(path)]) == 2
    err = capsys.readouterr().err
    assert err == "error: notes.md has no generated-results markers\n"
    assert path.read_bytes() == content.encode("utf-8")
    assert fake_db["order"] == []


def test_run_publish_write_error_exits_2(env, fake_db, tmp_path, capsys):
    folder = tmp_path / "missing-folder"
    path = folder / "results.md"
    assert run(["run", "--state", "GA", "--no-save", "--publish", str(path)]) == 2
    err = capsys.readouterr().err
    assert err == f"error: cannot publish to {path}: folder {folder} does not exist\n"
    assert "Traceback" not in err
    assert fake_db["order"] == []  # refused before any database or embedding work
    assert not folder.exists()


def test_run_publish_under_a_file_exits_2(env, fake_db, tmp_path, capsys):
    parent = tmp_path / "a-file"
    parent.write_bytes(b"x")
    path = parent / "results.md"
    assert run(["run", "--state", "GA", "--no-save", "--publish", str(path)]) == 2
    err = capsys.readouterr().err
    assert err == f"error: cannot publish to {path}: {parent} is not a folder\n"
    assert fake_db["order"] == []
    assert parent.read_bytes() == b"x"


def test_run_publish_under_a_grandparent_file_exits_2(env, fake_db, tmp_path, capsys):
    a_file = tmp_path / "file.md"
    a_file.write_bytes(b"x")
    path = a_file / "sub" / "out.md"
    assert run(["run", "--state", "GA", "--no-save", "--publish", str(path)]) == 2
    err = capsys.readouterr().err
    assert err == f"error: cannot publish to {path}: {a_file} is not a folder\n"
    assert fake_db["order"] == []
    assert a_file.read_bytes() == b"x"


def test_run_publish_error_after_the_run_exits_2(env, fake_db, tmp_path, monkeypatch, capsys):
    path = tmp_path / "eval-results.md"
    data = marked_file(path)

    def fail(src, dst):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(report_module.os, "replace", fail)
    assert run(["run", "--state", "GA", "--no-save", "--publish", str(path)]) == 2
    err = capsys.readouterr().err
    assert err == f"error: cannot publish to {path}: Access is denied\n"
    assert fake_db["order"] == ["connect", "index", "scope"]  # the run happened
    assert path.read_bytes() == data
    assert sorted(p.name for p in tmp_path.iterdir()) == ["eval-results.md"]


def test_run_publish_to_a_folder_exits_2(env, fake_db, tmp_path, capsys):
    folder = tmp_path / "a-folder"
    folder.mkdir()
    assert run(["run", "--state", "GA", "--no-save", "--publish", str(folder)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: cannot publish to ") and err.count("\n") == 1
    assert fake_db["order"] == []


def test_run_publish_with_answers_names_the_model_and_leaks_nothing(
    env, fake_db, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("EMBEDDING_MODEL", f"C:\\{FOLDER}\\bge-m3")
    path = tmp_path / "eval-results.md"
    marked_file(path)
    provider = FakeProvider(direct_reply(point(DEPOSIT_POINT, "S2")))
    argv = ["run", "--state", "GA", "--answers", "--publish", str(path), "--out", "out"]
    assert run(argv, provider=provider) == 0
    assert provider.calls
    text = path.read_text(encoding="utf-8")
    assert "- Answering model: `ollama:qwen2:7b`" in text
    assert "- Embedding model: `bge-m3`" in text
    assert "| expected_cited | " in text
    first_question = "How long does a landlord in Georgia have to return"  # GA-LT-01
    for leaked in (
        DB_PASSWORD,
        "postgresql://",
        f"127.0.0.1:{env}",
        API_KEY,
        "ANTHROPIC_API_KEY",
        "DATABASE_URL",
        FOLDER,
        str(tmp_path),
        tmp_path.name,
        PIECE_TEXT,
        DEPOSIT_POINT,
        "within one month",
        first_question,
    ):
        assert leaked not in text, leaked
    run_dir = next((tmp_path / "out").iterdir())
    data = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert data["run"]["embedding_model"] == "bge-m3"
    assert data["run"]["answering_model"] == "ollama:qwen2:7b"
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "- Answering model: `ollama:qwen2:7b`" in summary and FOLDER not in summary
