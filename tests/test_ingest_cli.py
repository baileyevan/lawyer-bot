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


# --- Milestone 3, AC22-AC23: `python -m lawyer_bot.ingest opinions ...` ---

CL_DAY = "2026-09-30"


def cl_bucket():
    from fixtures.cl_scenario import scenario
    from fixtures.courtlistener import FakeBucket, snapshot_files

    return FakeBucket(snapshot_files(CL_DAY, scenario()))


def fake_statutes(settings):
    from lawyer_bot.ingest.courtlistener import CorpusStatute

    return [CorpusStatute("GA", "O.C.G.A. § 44-7-34", ("landlord_tenant",))]


def run_opinions(argv, bucket=None, embedder=None, statutes=fake_statutes, free=10**12):
    return main(
        ["opinions", *argv],
        transport=bucket.transport() if bucket else None,
        embedder_factory=(lambda settings: embedder) if embedder else None,
        sleep=lambda seconds: None,
        statutes_loader=statutes,
        disk_free=lambda path: free,
    )


def test_opinions_all_up_to_build_then_db_failure(env, capsys):
    data_dir, port = env
    assert run_opinions(["all"], cl_bucket(), FakeEmbedder()) == 1
    captured = capsys.readouterr()
    out = summary(captured.out)
    assert out["snapshot"] == CL_DAY and out["As-of Date"] == CL_DAY
    assert out["files downloaded"] == "5" and out["files already present"] == "0"
    assert out["Corpus Statutes used for rule (a)"] == "1"
    assert out["clusters kept"] == "12"
    assert out["Opinions matching rule (a)"] == "4"
    assert out["Opinions matching rule (b)"] == "5"
    assert out["Opinions selected by rule (a)"] == "4"  # all fit the packaged cap of 20
    assert out["Opinions selected by rule (b)"] == "5"
    assert out["Opinions selected"] == "7"  # every match fits the packaged caps; 116 is a dup
    assert out["Opinions skipped (short text)"] == "1"
    assert out["clusters skipped (no controlling Opinion)"] == "1"
    assert out["rows skipped (unparsable)"] == "0"
    assert out["duplicate citations"] == "1"
    assert "warning: duplicate citation 99 Cal. 3d 501" in captured.err
    last = captured.err.strip().splitlines()[-1]
    assert last.startswith(f"error: cannot connect to the database at 127.0.0.1:{port}")
    assert DB_PASSWORD not in captured.err + captured.out
    processed = data_dir / "processed" / "courtlistener" / CL_DAY
    meta = json.loads((processed / "snapshot.json").read_text(encoding="utf-8"))
    assert meta["as_of_date"] == CL_DAY and meta["corpus_statutes_used"] == 1
    assert meta["counts"]["selected"] == 7
    assert (data_dir / "raw" / "courtlistener" / CL_DAY / "manifest.json").is_file()


def test_opinions_as_of_override_and_second_download(env, capsys):
    bucket = cl_bucket()
    assert run_opinions(["download"], bucket) == 0
    capsys.readouterr()
    assert run_opinions(["download", "--as-of", "2026-10-15"], bucket) == 0
    out = summary(capsys.readouterr().out)
    assert (out["files downloaded"], out["files already present"]) == ("0", "5")
    assert out["As-of Date"] == "2026-10-15"
    assert run_opinions(["build"]) == 0
    assert summary(capsys.readouterr().out)["As-of Date"] == "2026-10-15"
    assert run_opinions(["build", "--as-of", "2026-11-01"]) == 0
    assert summary(capsys.readouterr().out)["As-of Date"] == "2026-11-01"


def test_opinions_unknown_snapshot(env, capsys):
    assert run_opinions(["download", "--snapshot", "2020-01-01"], cl_bucket()) == 2
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1
    assert "unknown snapshot 2020-01-01" in err and CL_DAY in err


@pytest.mark.parametrize(
    "argv", [["--snapshot", "2026-13-01"], ["--snapshot", "../x"], ["--as-of", "2026-02-30"]]
)
def test_opinions_bad_arguments_exit_2(env, argv):
    with pytest.raises(SystemExit) as exc_info:
        run_opinions(["download", *argv])
    assert exc_info.value.code == 2


def test_opinions_disk_space_refused(env, capsys):
    data_dir, _ = env
    bucket = cl_bucket()
    assert run_opinions(["download"], bucket, free=10) == 2
    err = capsys.readouterr().err.strip()
    assert "not enough free disk space" in err and "GB is free" in err
    assert bucket.file_requests() == []


def test_opinions_build_reads_statutes_from_unreachable_db(env, capsys):
    _, port = env
    assert run_opinions(["download"], cl_bucket()) == 0
    capsys.readouterr()
    assert run_opinions(["build"], statutes=None) == 1
    err = capsys.readouterr().err.strip()
    assert err.startswith(f"error: cannot connect to the database at 127.0.0.1:{port}")
    assert DB_PASSWORD not in err


def test_opinions_steps_need_earlier_steps(env, capsys):
    assert run_opinions(["build"]) == 2
    assert "run `python -m lawyer_bot.ingest opinions download`" in capsys.readouterr().err
    assert run_opinions(["load"], embedder=FakeEmbedder()) == 2
    assert "run `python -m lawyer_bot.ingest opinions build`" in capsys.readouterr().err


def test_opinions_network_failure(env, capsys):
    data_dir, _ = env
    calls = []
    transport = httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(503))
    assert main(["opinions", "download"], transport=transport, sleep=lambda s: None) == 1
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1 and "after 3 attempts" in err
    assert len(calls) == 3
    assert not data_dir.exists() or not any(p.is_file() for p in data_dir.rglob("*"))


@pytest.mark.db
def test_opinions_all_end_to_end_with_database(
    env, archive, capsys, monkeypatch, db_conn, test_schema_url
):
    from lawyer_bot.db import apply_schema

    apply_schema(db_conn)
    monkeypatch.setenv("DATABASE_URL", test_schema_url)
    assert run(["georgia", "all"], archive, FakeEmbedder()) == 0
    capsys.readouterr()
    statutes_before = db_conn.execute(
        "SELECT a.*, p.* FROM authority a JOIN piece p ON p.authority_id = a.id "
        "WHERE a.kind = 'statute' ORDER BY a.id, p.position"
    ).fetchall()
    assert run_opinions(["all"], cl_bucket(), FakeEmbedder(), statutes=None) == 0
    out = summary(capsys.readouterr().out)
    # The synthetic Title 44 has O.C.G.A. § 44-7-34, so rule (a) uses the real Statute list.
    assert out["Corpus Statutes used for rule (a)"] == "5"
    assert out["Opinions matching rule (a)"] == "4"
    assert out["Authorities loaded"] == "7"
    assert out["Authorities removed"] == "0"
    assert out["embeddings reused"] == "0"
    assert out["Opinions marked overruled (full)"] == "1"  # 114 overrules 102
    assert out["Opinions marked overruled (partial)"] == "0"
    rerun = FakeEmbedder()
    assert run_opinions(["load"], embedder=rerun) == 0
    out = summary(capsys.readouterr().out)
    assert out["embeddings computed"] == "0" and rerun.embedded == []
    statutes_after = db_conn.execute(
        "SELECT a.*, p.* FROM authority a JOIN piece p ON p.authority_id = a.id "
        "WHERE a.kind = 'statute' ORDER BY a.id, p.position"
    ).fetchall()
    assert statutes_after == statutes_before
    overruled = db_conn.execute(
        "SELECT metadata->>'cluster_id' FROM authority WHERE overruled"
    ).fetchall()
    assert overruled == [("102",)]


def test_opinions_load_without_embed_extra(env, capsys, monkeypatch):
    assert run_opinions(["download"], cl_bucket()) == 0
    assert run_opinions(["build"]) == 0
    capsys.readouterr()
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    assert run_opinions(["load"]) == 2
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1 and "uv sync --extra embed" in err
