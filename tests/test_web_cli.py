"""Milestone 7 AC1-AC5: `python -m lawyer_bot.web` startup, exit codes and health."""

import re
import socket
import subprocess
import sys
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient

from fixtures.answering import FakeProvider
from fixtures.ga_odt import FakeEmbedder
from fixtures.web import FakeClock, FakePool, FakePoolConn, web_settings
from lawyer_bot.answering import LlmError
from lawyer_bot.config import Settings
from lawyer_bot.web import __main__ as web_cli
from lawyer_bot.web import create_app
from lawyer_bot.web.services import CachedHealth, Services, build_services

DB_PASSWORD = "s3cret-web-pass"
FAKE_KEY = "sk-ant-test-NOT-A-REAL-KEY-77"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no local .env
    for name in (
        "LLM_PROVIDER",
        "ANTHROPIC_API_KEY",
        "EMBEDDING_MODEL",
        "EMBEDDING_DEVICE",
        "OLLAMA_BASE_URL",
        "OLLAMA_ALLOW_REMOTE_HTTP",
    ):
        monkeypatch.delenv(name, raising=False)
    port = free_port()
    monkeypatch.setenv("DATABASE_URL", f"postgresql://u:{DB_PASSWORD}@127.0.0.1:{port}/x")
    monkeypatch.setenv("OLLAMA_BASE_URL", f"http://127.0.0.1:{free_port()}")  # nothing there
    return port


class Runs:
    def __init__(self) -> None:
        self.calls: list[tuple[object, dict]] = []

    def __call__(self, app, **options) -> None:
        self.calls.append((app, options))


def fake_build(pool=None, conn_error=None, order=None):
    """build_services with a fake database, so the startup runs offline."""

    def connect_fn(settings):
        if order is not None:
            order.append("connect")
        conn = FakePoolConn()
        if conn_error is not None:

            def execute(sql, params=None):
                raise conn_error

            conn.execute = execute
        return conn

    def build(settings, **kwargs):
        if kwargs.get("embedder_factory") is None:
            kwargs["embedder_factory"] = lambda s: FakeEmbedder()
        return build_services(
            settings,
            connect_fn=connect_fn,
            pool_factory=lambda s: pool or FakePool(),
            notify=lambda message: None,
            **kwargs,
        )

    return build


def one_error_line(err: str) -> None:
    lines = [line for line in err.splitlines() if line.startswith("error: ")]
    assert len(lines) == 1, err
    assert "Traceback" not in err


# --- AC1, AC2: host, port and uvicorn options ---


def test_defaults_to_loopback_port_8000(env, capsys):
    runs = Runs()
    assert web_cli.main([], build_fn=fake_build(), provider=FakeProvider(), run_fn=runs) == 0
    ((app, options),) = runs.calls
    assert options == {
        "host": "127.0.0.1",
        "port": 8000,
        "access_log": False,
        "server_header": False,
        "proxy_headers": False,
    }
    assert "no authentication" not in capsys.readouterr().err


def test_host_and_port_override(env, capsys):
    runs = Runs()
    args = ["--host", "localhost", "--port", "8123"]
    assert web_cli.main(args, build_fn=fake_build(), provider=FakeProvider(), run_fn=runs) == 0
    assert runs.calls[0][1]["host"] == "localhost" and runs.calls[0][1]["port"] == 8123
    assert "no authentication" not in capsys.readouterr().err


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.20", "::", "example.test"])
def test_non_loopback_host_warns(env, host, capsys):
    runs = Runs()
    args = ["--host", host]
    assert web_cli.main(args, build_fn=fake_build(), provider=FakeProvider(), run_fn=runs) == 0
    warnings = [line for line in capsys.readouterr().err.splitlines() if "authentication" in line]
    assert warnings == [web_cli.NO_AUTH_WARNING]


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.2", "::1", "localhost"])
def test_loopback_hosts(host):
    assert web_cli.is_loopback(host)


def test_the_served_app_has_no_docs(env):
    runs = Runs()
    web_cli.main([], build_fn=fake_build(), provider=FakeProvider(), run_fn=runs)
    app = runs.calls[0][0]
    assert app.docs_url is None and app.redoc_url is None and app.openapi_url is None


def test_services_are_closed_after_the_server_stops(env):
    pool = FakePool()
    runs = Runs()
    web_cli.main([], build_fn=fake_build(pool), provider=FakeProvider(), run_fn=runs)
    assert pool.closed


# --- AC3: startup failures ---


def test_unreachable_database_exits_1_without_password(env, capsys):
    code = web_cli.main(
        [], embedder_factory=lambda s: FakeEmbedder(), provider=FakeProvider(), run_fn=Runs()
    )
    assert code == 1
    err = capsys.readouterr().err
    one_error_line(err)
    assert f"cannot connect to the database at 127.0.0.1:{env}" in err
    assert DB_PASSWORD not in err


def test_missing_tables_exit_1_with_hint(env, capsys):
    build = fake_build(conn_error=psycopg.errors.UndefinedTable("relation missing"))
    assert web_cli.main([], build_fn=build, provider=FakeProvider(), run_fn=Runs()) == 1
    err = capsys.readouterr().err
    one_error_line(err)
    assert "run: uv run python -m lawyer_bot.db init" in err


def test_unreadable_database_exits_1_redacted(env, capsys):
    build = fake_build(conn_error=psycopg.OperationalError(f"boom {DB_PASSWORD}\nmore"))
    assert web_cli.main([], build_fn=build, provider=FakeProvider(), run_fn=Runs()) == 1
    err = capsys.readouterr().err
    one_error_line(err)
    assert DB_PASSWORD not in err


def test_bad_settings_exit_2(env, monkeypatch, capsys):
    monkeypatch.setenv("WEB_RATE_LIMIT_PER_MINUTE", "0")
    order: list[str] = []
    runs = Runs()
    assert web_cli.main([], build_fn=fake_build(order=order), run_fn=runs) == 2
    one_error_line(capsys.readouterr().err)
    assert order == [] and runs.calls == []


def test_missing_anthropic_key_exits_2(env, monkeypatch, capsys):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert web_cli.main([], build_fn=fake_build(), run_fn=Runs()) == 2
    err = capsys.readouterr().err
    one_error_line(err)
    assert "ANTHROPIC_API_KEY" in err


def test_anthropic_key_never_printed(env, monkeypatch, capsys):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    build = fake_build(conn_error=psycopg.OperationalError("down"))
    assert web_cli.main([], build_fn=build, run_fn=Runs()) == 1
    captured = capsys.readouterr()
    assert FAKE_KEY not in captured.err + captured.out


def test_missing_embed_extra_exits_2_before_connecting(env, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    order: list[str] = []

    def build(settings, **kwargs):
        kwargs["embedder_factory"] = None  # the real default: needs the extra
        return build_services(
            settings,
            connect_fn=lambda s: order.append("connect"),
            notify=lambda m: None,
            **kwargs,
        )

    assert web_cli.main([], build_fn=build, provider=FakeProvider(), run_fn=Runs()) == 2
    err = capsys.readouterr().err
    one_error_line(err)
    assert "uv sync --extra embed" in err
    assert order == []


def test_dimension_mismatch_exits_2_and_closes_the_pool(env, capsys):
    pool = FakePool()
    build = fake_build(pool)
    code = web_cli.main(
        [],
        build_fn=build,
        embedder_factory=lambda s: FakeEmbedder("other/model", 768),
        provider=FakeProvider(),
        run_fn=Runs(),
    )
    assert code == 2
    err = capsys.readouterr().err
    one_error_line(err)
    assert "768" in err
    assert pool.closed


def test_refused_ollama_url_exits_2(env, monkeypatch, capsys):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://10.1.2.3:11434")
    assert web_cli.main([], build_fn=fake_build(), run_fn=Runs()) == 2
    err = capsys.readouterr().err
    one_error_line(err)
    assert "OLLAMA_ALLOW_REMOTE_HTTP" in err and "10.1.2.3" not in err


# --- AC4: an unreachable answering model only warns ---


def test_unreachable_answering_model_warns_and_serves(env, capsys):
    runs = Runs()
    assert web_cli.main([], build_fn=fake_build(), run_fn=runs) == 0  # real Ollama provider
    assert len(runs.calls) == 1
    err = capsys.readouterr().err
    assert err.count(web_cli.MODEL_DOWN_WARNING) == 1


def test_reachable_answering_model_does_not_warn(env, capsys):
    runs = Runs()

    class PingingProvider(FakeProvider):
        def ping(self):
            return None

    assert web_cli.main([], build_fn=fake_build(), provider=PingingProvider(), run_fn=runs) == 0
    assert web_cli.MODEL_DOWN_WARNING not in capsys.readouterr().err


# --- AC5: /api/health ---


class Provider(FakeProvider):
    def __init__(self, error=None):
        super().__init__()
        self.error = error
        self.pings = 0

    def ping(self):
        self.pings += 1
        if self.error is not None:
            raise self.error


def health_client(pool=None, provider=None, clock=None):
    clock = clock or FakeClock()
    services = build_services(
        web_settings(),
        embedder_factory=lambda s: FakeEmbedder(),
        provider=provider or Provider(),
        connect_fn=lambda s: FakePoolConn(),
        pool_factory=lambda s: pool or FakePool(),
        clock=clock,
        notify=lambda m: None,
    )
    return TestClient(create_app(web_settings(), services)), services


def test_health_ok():
    client, _ = health_client()
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "checks": {"database": "ok", "search_model": "ok", "answering_model": "ok"},
    }


def test_health_reports_fixed_reasons_with_503():
    secret = "http://user:pw@10.0.0.1:11434 sk-ant-secret"
    pool = FakePool()
    client, _ = health_client(pool=pool, provider=Provider(LlmError(secret)))
    pool.error = psycopg.OperationalError(secret)
    response = client.get("/api/health")
    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "checks": {
            "database": "unreachable",
            "search_model": "ok",
            "answering_model": "unreachable",
        },
    }
    assert "pw" not in response.text and "sk-ant" not in response.text


def test_health_database_check_runs_select_1_through_the_pool():
    pool = FakePool()
    client, _ = health_client(pool=pool)
    client.get("/api/health")
    assert pool.checkouts == 1 and pool.conn.executed == ["SELECT 1"]


def test_health_is_cached_for_10_seconds():
    clock = FakeClock()
    provider = Provider()
    client, _ = health_client(provider=provider, clock=clock)
    for _ in range(3):
        client.get("/api/health")
    assert provider.pings == 1
    clock.advance(9.9)
    client.get("/api/health")
    assert provider.pings == 1
    clock.advance(0.1)
    client.get("/api/health")
    assert provider.pings == 2


def test_cached_health_turns_any_exception_into_the_fixed_reason():
    def boom():
        raise RuntimeError("secret detail")

    report = CachedHealth({"database": boom, "search_model": lambda: None})()
    assert report == {
        "status": "unavailable",
        "checks": {"database": "unreachable", "search_model": "ok"},
    }


def test_health_without_ping_counts_as_ok():
    services = Services(search_fn=lambda q, s, k: [], provider=FakeProvider(), health=lambda: {})
    assert services.ping is None


# --- the command line imports no model library ---


def test_help_imports_no_model_library():
    script_text = (
        "import sys\n"
        "from lawyer_bot.web.__main__ import main\n"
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


# --- AC37: documentation ---


def test_env_example_lists_the_web_settings_and_they_load(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    example = (root / ".env.example").read_text(encoding="utf-8")
    for key in (
        "WEB_RATE_LIMIT_PER_MINUTE",
        "WEB_MAX_CONCURRENT_ANSWERS",
        "WEB_ALLOWED_HOSTS",
        "OLLAMA_ALLOW_REMOTE_HTTP",
    ):
        assert re.search(rf"^{key}=\S", example, flags=re.MULTILINE), key
    env_file = tmp_path / "example.env"
    env_file.write_text(example, encoding="utf-8")
    for name in ("WEB_ALLOWED_HOSTS", "WEB_RATE_LIMIT_PER_MINUTE", "OLLAMA_ALLOW_REMOTE_HTTP"):
        monkeypatch.delenv(name, raising=False)
    loaded = Settings(_env_file=env_file)
    assert loaded.web_rate_limit_per_minute == 10 and loaded.web_max_concurrent_answers == 2
    assert loaded.allowed_hosts == ["127.0.0.1", "localhost"]
    assert loaded.ollama_allow_remote_http is False


def test_readme_documents_the_web_chat():
    # Milestone 8 AC12: the README's "Web chat" section moved to docs/web.md.
    page = Path(__file__).resolve().parents[1] / "docs" / "web.md"
    section = page.read_text(encoding="utf-8")
    assert section.startswith("# Web chat\n")
    assert "python -m lawyer_bot.web" in section
    assert "no authentication" in section.lower() and "127.0.0.1" in section
    assert "stores nothing" in section
    for key in (
        "WEB_RATE_LIMIT_PER_MINUTE",
        "WEB_MAX_CONCURRENT_ANSWERS",
        "WEB_ALLOWED_HOSTS",
        "OLLAMA_ALLOW_REMOTE_HTTP",
    ):
        assert key in section


@pytest.mark.parametrize("hosts", ["*", "127.0.0.1,*", "*.example.test", " , "])
def test_wildcard_or_empty_allowed_hosts_exit_2(env, monkeypatch, capsys, hosts):
    monkeypatch.setenv("WEB_ALLOWED_HOSTS", hosts)
    order: list[str] = []
    runs = Runs()
    assert web_cli.main([], build_fn=fake_build(order=order), run_fn=runs) == 2
    err = capsys.readouterr().err
    one_error_line(err)
    assert web_cli.WILDCARD_HOSTS_ERROR in err
    assert order == [] and runs.calls == []
