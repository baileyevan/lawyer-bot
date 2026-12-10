"""Fakes for the web tests: an app over fake search, provider and health, and a client."""

from contextlib import contextmanager
from dataclasses import dataclass, field

from fastapi.testclient import TestClient

from fixtures.answering import FakeProvider, FakeSearchFn
from lawyer_bot.config import Settings
from lawyer_bot.web import create_app
from lawyer_bot.web.services import Services

OK_HEALTH = {
    "status": "ok",
    "checks": {"database": "ok", "search_model": "ok", "answering_model": "ok"},
}
JSON = {"content-type": "application/json"}


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@dataclass
class Web:
    client: TestClient
    search: FakeSearchFn
    provider: FakeProvider
    clock: FakeClock
    app: object
    health_calls: list[int] = field(default_factory=list)

    def chat(self, message, state=None, pending_situation=None, **extra):
        body = {"state": state, "pending_situation": pending_situation, "message": message}
        body.update(extra)
        return self.client.post("/api/chat", json=body)


def web_settings(**values) -> Settings:
    values.setdefault("web_allowed_hosts", "testserver,127.0.0.1")
    values.setdefault("web_rate_limit_per_minute", 1000)
    return Settings(_env_file=None, **values)


def make_web(
    *replies,
    results=None,
    search_error=None,
    health=None,
    settings=None,
    slot_wait_seconds=1.0,
    raise_server_exceptions=True,
) -> Web:
    search = FakeSearchFn(results, search_error)
    provider = FakeProvider(*replies)
    clock = FakeClock()
    calls: list[int] = []
    report = health or OK_HEALTH

    def fake_health():
        calls.append(1)
        return report

    services = Services(search_fn=search, provider=provider, health=fake_health)
    app = create_app(
        settings or web_settings(), services, clock=clock, slot_wait_seconds=slot_wait_seconds
    )
    client = TestClient(app, raise_server_exceptions=raise_server_exceptions)
    return Web(client, search, provider, clock, app, calls)


class FakePoolConn:
    """A connection with just enough for the table check and the health check."""

    def __init__(self) -> None:
        self.read_only = False
        self.executed: list[str] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @contextmanager
    def transaction(self):
        yield

    def execute(self, sql, params=None):
        self.executed.append(sql)
        return self


class FakePool:
    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error
        self.closed = False
        self.checkouts = 0
        self.conn = FakePoolConn()

    @contextmanager
    def connection(self, timeout=None):
        self.checkouts += 1
        if self.error is not None:
            raise self.error
        yield self.conn

    def close(self) -> None:
        self.closed = True
