"""AC1, AC3, AC4, AC16, AC17: `python -m lawyer_bot.ingest georgia ...` without a database."""

import json
import socket
import sys

import httpx
import pytest

from fixtures.ga_odt import FakeArchive, FakeEmbedder, odt_bytes, title_9, title_44
from lawyer_bot.ingest.__main__ import main

RELEASE = "release86.2022.11"
DB_PASSWORD = "s3cret-ingest-pass"
SCOPE_TITLES = ["9", "10", "11", "18", "33", "34", "40", "44", "45", "51"]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def synthetic_release() -> dict[str, bytes]:
    files = {}
    for title in SCOPE_TITLES:
        paragraphs = {"9": title_9(), "44": title_44()}.get(title, [f"TITLE {title} Synthetic"])
        files[f"gov.ga.ocga.title.{int(title):02d}.odt"] = odt_bytes(paragraphs)
    return files


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no local .env
    for name in ("LLM_PROVIDER", "ANTHROPIC_API_KEY", "EMBEDDING_MODEL", "EMBEDDING_DEVICE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    port = free_port()
    monkeypatch.setenv("DATABASE_URL", f"postgresql://u:{DB_PASSWORD}@127.0.0.1:{port}/x")
    return tmp_path / "data", port


@pytest.fixture
def archive():
    return FakeArchive({RELEASE: synthetic_release()})


def run(argv, archive=None, embedder=None):
    return main(
        argv,
        transport=archive.transport() if archive else None,
        embedder_factory=(lambda settings: embedder) if embedder else None,
        sleep=lambda seconds: None,
    )


def summary(out: str) -> dict[str, str]:
    return dict(line.split(": ", 1) for line in out.strip().splitlines())


def read_sections(data_dir):
    path = data_dir / "processed" / "ga" / RELEASE / "sections.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_download_then_build(env, archive, capsys):
    data_dir, _ = env
    assert run(["georgia", "download"], archive) == 0
    out = summary(capsys.readouterr().out)
    assert out["release"] == RELEASE
    assert out["As-of Date"] == "2022-11-01"
    assert out["files downloaded"] == "10"

    assert run(["georgia", "build"]) == 0
    captured = capsys.readouterr()
    out = summary(captured.out)
    assert out["sections parsed"] == "7"  # includes the duplicate
    # 44-7-1, 44-7-34, 44-7-34.1 (T44 Ch7), 9-3-33 (T9 Ch3), 9-11-67.1 (section); not 44-1-1
    assert out["sections in scope"] == "5"
    assert out["sections skipped (repealed/reserved/empty)"] == "2"
    assert out["duplicate citations"] == "1"
    assert "warning: duplicate citation O.C.G.A. § 44-7-34" in captured.err
    assert "warning: scope entry Title 51 Chapter 1 matched no section" in captured.err

    records = read_sections(data_dir)
    by_number = {r["number"]: r for r in records}
    assert set(by_number) == {"44-7-1", "44-7-34", "44-7-34.1", "9-3-33", "9-11-67.1"}
    assert by_number["44-7-34"]["practice_areas"] == ["landlord_tenant"]
    assert by_number["9-3-33"]["practice_areas"] == ["personal_injury"]
    assert by_number["44-7-34"]["source_url"] == (
        f"https://archive.org/download/gov.ga.ocga.2018/{RELEASE}/gov.ga.ocga.title.44.odt"
    )


def test_all_runs_every_step_and_reports_db_failure_safely(env, archive, capsys):
    _, port = env
    assert run(["georgia", "all", "--as-of", "2022-12-15"], archive, FakeEmbedder()) == 1
    captured = capsys.readouterr()
    out = summary(captured.out)
    assert out["files downloaded"] == "10"
    assert out["sections in scope"] == "5"
    assert out["As-of Date"] == "2022-12-15"
    last = captured.err.strip().splitlines()[-1]
    assert last.startswith(f"error: cannot connect to the database at 127.0.0.1:{port}")
    assert DB_PASSWORD not in captured.err + captured.out


def test_second_download_skips_present_files(env, archive, capsys):
    assert run(["georgia", "download"], archive) == 0
    assert run(["georgia", "download"], archive) == 0
    out = summary(capsys.readouterr().out.split("files already present: 0", 1)[1])
    assert out["files downloaded"] == "0"
    assert out["files already present"] == "10"


def test_unknown_release(env, archive, capsys):
    assert run(["georgia", "download", "--release", "release99.2030.01"], archive) == 2
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1
    assert "unknown release release99.2030.01" in err and RELEASE in err


@pytest.mark.parametrize("argv", [["--as-of", "2022-13-40"], ["--release", "../../etc"]])
def test_bad_arguments_exit_2(env, argv, capsys):
    with pytest.raises(SystemExit) as exc_info:
        run(["georgia", "download", *argv])
    assert exc_info.value.code == 2


def test_network_failure_after_retries(env, capsys):
    data_dir, _ = env
    failing = FakeArchive({}, override=lambda request: httpx.Response(503))
    assert run(["georgia", "download"], failing) == 1
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1 and "after 3 attempts" in err
    assert len(failing.requests) == 3
    assert not data_dir.exists() or not any(p.is_file() for p in data_dir.rglob("*"))


def test_md5_mismatch(env, capsys):
    data_dir, _ = env
    tampered = FakeArchive(
        {RELEASE: synthetic_release()},
        override=lambda r: httpx.Response(200, content=b"x") if "title" in r.url.path else None,
    )
    assert run(["georgia", "download"], tampered) == 1
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1 and "md5 mismatch" in err
    assert not any(p.is_file() for p in data_dir.rglob("*"))


def test_metadata_without_odt_release(env, capsys):
    empty = FakeArchive({"release86.2022.11": {"gov.ga.ocga.title.44.rtf": b"rtf"}})
    assert run(["georgia", "download"], empty) == 1
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1 and "no release" in err


def test_build_without_download(env, capsys):
    assert run(["georgia", "build"]) == 2
    assert "run `python -m lawyer_bot.ingest georgia download`" in capsys.readouterr().err


def test_load_without_sections_file(env, capsys):
    data_dir, _ = env
    (data_dir / "processed" / "ga" / RELEASE).mkdir(parents=True)
    assert run(["georgia", "load"], embedder=FakeEmbedder()) == 2
    err = capsys.readouterr().err.strip()
    assert "sections.jsonl not found" in err
    assert "run `python -m lawyer_bot.ingest georgia build`" in err


def test_load_refuses_empty_snapshot(env, capsys):
    data_dir, _ = env
    directory = data_dir / "processed" / "ga" / RELEASE
    directory.mkdir(parents=True)
    (directory / "sections.jsonl").write_text("", encoding="utf-8")
    assert run(["georgia", "load"], embedder=FakeEmbedder()) == 2
    assert "no in-scope sections" in capsys.readouterr().err


def test_load_without_embed_extra(env, archive, capsys, monkeypatch):
    assert run(["georgia", "download"], archive) == 0
    assert run(["georgia", "build"]) == 0
    capsys.readouterr()
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    assert run(["georgia", "load"]) == 2
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1
    assert "uv sync --extra embed" in err


def test_load_unreachable_database(env, archive, capsys):
    _, port = env
    assert run(["georgia", "download"], archive) == 0
    assert run(["georgia", "build"]) == 0
    capsys.readouterr()
    assert run(["georgia", "load"], embedder=FakeEmbedder()) == 1
    captured = capsys.readouterr()
    assert len(captured.err.strip().splitlines()) == 1
    assert f"cannot connect to the database at 127.0.0.1:{port}" in captured.err
    assert DB_PASSWORD not in captured.err + captured.out


@pytest.mark.db
def test_all_end_to_end_with_database(env, archive, capsys, monkeypatch, db_conn, test_schema_url):
    from lawyer_bot.db import apply_schema

    apply_schema(db_conn)
    monkeypatch.setenv("DATABASE_URL", test_schema_url)
    embedder = FakeEmbedder()
    assert run(["georgia", "all"], archive, embedder) == 0
    out = summary(capsys.readouterr().out)
    assert out["Authorities loaded"] == "5"
    assert out["Authorities removed"] == "0"
    assert out["embeddings computed"] == "5"
    assert out["embeddings reused"] == "0"
    assert out["embeddings truncated"] == "0"

    rerun = FakeEmbedder()
    assert run(["georgia", "load"], embedder=rerun) == 0
    out = summary(capsys.readouterr().out)
    assert (out["embeddings computed"], out["embeddings reused"]) == ("0", "5")
    assert rerun.embedded == []
    count = db_conn.execute(
        "SELECT count(*) FROM authority WHERE kind = 'statute' AND jurisdiction = 'GA'"
    ).fetchone()[0]
    assert count == 5
