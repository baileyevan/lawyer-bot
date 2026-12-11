"""Milestone 7 AC19, AC21-AC28: safe links, error bodies, logging, headers and limits."""

import logging
import re
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient

from fixtures.answering import FakeProvider, FakeSearchFn, assessment_reply, direct_reply, point
from fixtures.web import JSON, make_web, web_settings
from lawyer_bot.answering import LlmError
from lawyer_bot.config import Settings
from lawyer_bot.web import create_app
from lawyer_bot.web.schemas import MAX_URL_CHARS, safe_link
from lawyer_bot.web.security import CONTENT_SECURITY_POLICY, MAX_BODY_BYTES, RateLimiter
from lawyer_bot.web.services import Services

SENTINEL = "SENTINEL-jane-doe-acct-99887766"
SITUATION = f"My landlord kept my whole deposit {SENTINEL} and never gave me a list."
GOOD = direct_reply(point("The landlord must return the deposit within one month.", "S1"))
GENERIC_500 = {"error": "Something went wrong on the server."}


# --- AC19: safe links ---


@pytest.mark.parametrize(
    "url",
    [
        "https://archive.org/details/gov.ga.ocga.2022/44-7-34",
        "http://example.test/a?b=c#d",
        "HTTPS://EXAMPLE.TEST/x",
    ],
)
def test_safe_link_keeps_http_and_https(url):
    assert safe_link(url) == url


@pytest.mark.parametrize(
    "url",
    [
        None,
        "",
        "javascript:alert(1)",
        "JavaScript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "vbscript:msgbox",
        "file:///etc/passwd",
        "mailto:a@b.test",
        "//evil.test/x",
        "/relative/path",
        "https://",
        "https:///nohost",
        "https://exa mple.test/",
        " https://example.test/",
        "https://example.test/\n",
        "https://example.test/\t",
        "https://example.test/\x00",
        "https://example.test/​",
        "https:\\\\evil.test",
        "https://user:pw@example.test/",
        "https://example.test/" + "a" * MAX_URL_CHARS,
        "ftp://example.test/",
        12,
    ],
)
def test_safe_link_refuses_everything_else(url):
    assert safe_link(url) is None


def test_safe_link_accepts_exactly_the_maximum_length():
    url = "https://example.test/" + "a" * (MAX_URL_CHARS - len("https://example.test/"))
    assert len(url) == MAX_URL_CHARS and safe_link(url) == url


# --- AC21: fixed error bodies ---


def assert_no_echo(response, *needles):
    for needle in (SENTINEL, *needles):
        assert needle not in response.text
        for value in response.headers.values():
            assert needle not in value


def test_422_does_not_echo_input():
    web = make_web()
    response = web.client.post(
        "/api/chat", json={"state": "GA", "message": SENTINEL, SENTINEL: SENTINEL}
    )
    assert response.status_code == 422
    assert response.json() == {"error": "The request is not valid."}
    assert_no_echo(response)


def test_malformed_json_does_not_echo_input():
    web = make_web()
    response = web.client.post("/api/chat", content=f'{{"{SENTINEL}'.encode(), headers=JSON)
    assert response.status_code == 422
    assert_no_echo(response)


def test_404_405_413_415_have_fixed_bodies():
    web = make_web()
    not_found = web.client.get(f"/{SENTINEL}")
    assert not_found.status_code == 404 and not_found.json() == {"error": "Not found."}
    static_missing = web.client.get(f"/static/{SENTINEL}.js")
    assert static_missing.status_code == 404
    method = web.client.get("/api/chat", params={"q": SENTINEL})
    assert method.status_code == 405 and method.json() == {"error": "Method not allowed."}
    too_big = web.client.post("/api/chat", content=SENTINEL.encode() * 5000, headers=JSON)
    assert too_big.status_code == 413
    assert too_big.json() == {"error": "The request is too large."}
    wrong_type = web.client.post("/api/chat", content=SENTINEL.encode())
    assert wrong_type.status_code == 415
    for response in (not_found, static_missing, method, too_big, wrong_type):
        assert_no_echo(response)


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_docs_are_disabled(path):
    assert make_web().client.get(path).status_code == 404


# --- AC22: unhandled exceptions ---


def test_unhandled_exception_is_a_generic_500(monkeypatch, caplog):
    from lawyer_bot.web import app as app_module

    def boom(*args, **kwargs):
        raise RuntimeError(f"forced failure {SENTINEL}")

    monkeypatch.setattr(app_module.Conversation, "from_state", boom)
    web = make_web()
    caplog.set_level(logging.DEBUG)
    response = web.chat(f"question {SENTINEL}", state="GA")
    assert response.status_code == 500
    assert response.json() == GENERIC_500
    assert_no_echo(response)
    assert response.headers["content-security-policy"] == CONTENT_SECURITY_POLICY
    records = [r for r in caplog.records if r.name == "lawyer_bot.web"]
    assert [r.getMessage() for r in records] == ["unhandled exception: RuntimeError"]
    assert all(r.exc_info is None for r in caplog.records)
    # The answer slot was given back.
    assert web.app.state.answer_slots.acquire(timeout=0)


def test_health_exception_is_a_generic_500():
    def broken():
        raise ValueError(SENTINEL)

    services = Services(search_fn=FakeSearchFn(), provider=FakeProvider(), health=broken)
    client = TestClient(create_app(web_settings(), services))
    response = client.get("/api/health")
    assert response.status_code == 500 and response.json() == GENERIC_500
    assert_no_echo(response)


# --- AC23: nothing logged, stored or cached ---


def test_no_chat_content_in_any_log_record(caplog, monkeypatch):
    caplog.set_level(logging.DEBUG)
    for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access", "fastapi", "httpx"):
        logging.getLogger(name).setLevel(logging.DEBUG)
    assessment = assessment_reply(elements=[point("A landlord must return the deposit.", "S1")])
    web = make_web(assessment)
    replies = f"It was last month. {SENTINEL}"
    responses = [
        web.chat("/state GA"),
        web.chat(SITUATION, state="GA"),
        web.chat(replies, state="GA", pending_situation=SITUATION),
        web.chat(f"How long to return a deposit? {SENTINEL}", state="GA"),
        web.client.post("/api/chat", json={"message": SENTINEL, "bogus": SENTINEL}),
    ]
    web.provider.replies = [LlmError("down")]
    responses.append(web.chat(f"How long to return a deposit? {SENTINEL}", state="GA"))
    web.search.error = psycopg.OperationalError(f"db {SENTINEL}")
    responses.append(web.chat(f"How long to return a deposit? {SENTINEL}", state="GA"))

    from lawyer_bot.web import app as app_module

    def boom(*args, **kwargs):
        raise RuntimeError(SENTINEL)

    monkeypatch.setattr(app_module.Conversation, "from_state", boom)
    responses.append(web.chat(f"question {SENTINEL}", state="GA"))

    assert [r.status_code for r in responses] == [200, 200, 200, 200, 422, 200, 200, 500]
    for record in caplog.records:
        text = record.getMessage() + repr(record.args) + str(record.exc_text or "")
        assert SENTINEL not in text
        assert "kept my whole deposit" not in text
    for response in responses:
        assert "set-cookie" not in response.headers
        assert response.headers["cache-control"] == "no-store"
    assert web.client.cookies == {}


def test_api_and_page_responses_are_not_cached():
    web = make_web()
    assert web.client.get("/api/health").headers["cache-control"] == "no-store"
    assert web.client.get("/").headers["cache-control"] == "no-store"
    assert web.chat("/state GA").headers["cache-control"] == "no-store"


def test_the_web_package_writes_no_files_and_sets_no_cookies():
    package = Path(__file__).resolve().parents[1] / "src" / "lawyer_bot" / "web"
    builtin_open = re.compile(r"(?<![\w.])open\(")
    for path in package.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not builtin_open.search(text), path.name
        for needle in ("write_text", "write_bytes", "set_cookie", "FileHandler"):
            assert needle not in text, (path.name, needle)


# --- AC24: security headers ---


@pytest.mark.parametrize("path", ["/", "/static/app.js", "/static/style.css", "/api/health"])
def test_security_headers_on_every_response(path):
    response = make_web().client.get(path)
    assert response.status_code == 200
    assert response.headers["content-security-policy"] == (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
        "connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    )
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "server" not in response.headers


def test_security_headers_on_errors():
    web = make_web()
    for response in (web.client.get("/nope"), web.client.post("/api/chat", content=b"x")):
        assert response.headers["content-security-policy"] == CONTENT_SECURITY_POLICY
        assert response.headers["x-frame-options"] == "DENY"


def test_static_content_types():
    web = make_web()
    assert web.client.get("/static/app.js").headers["content-type"].startswith("text/javascript")
    assert web.client.get("/static/style.css").headers["content-type"].startswith("text/css")
    assert web.client.get("/").headers["content-type"].startswith("text/html")


# --- AC25: body limit ---


def test_body_over_32_kib_by_content_length_is_413():
    web = make_web()
    body = b'{"message": "' + b"a" * MAX_BODY_BYTES + b'"}'
    response = web.client.post("/api/chat", content=body, headers=JSON)
    assert response.status_code == 413
    assert web.provider.calls == [] and web.search.calls == []


def test_chunked_body_over_32_kib_is_413():
    web = make_web()

    def chunks():
        yield b'{"state": "GA", "pending_situation": null, "message": "'
        for _ in range(40):
            yield b"a" * 1024
        yield b'"}'

    response = web.client.post("/api/chat", content=chunks(), headers=JSON)
    assert "content-length" not in response.request.headers
    assert response.status_code == 413
    assert web.provider.calls == []


def test_chunked_body_within_the_limit_is_read():
    web = make_web()

    def chunks():
        yield b'{"state": "GA", "pending_situation": null, '
        yield b'"message": "/skip"}'

    response = web.client.post("/api/chat", content=chunks(), headers=JSON)
    assert response.status_code == 200


def test_body_of_exactly_32_kib_is_not_refused_for_size():
    web = make_web()
    prefix = b'{"state": "GA", "pending_situation": null, "message": "/skip", "pad": "'
    body = prefix + b"a" * (MAX_BODY_BYTES - len(prefix) - 2) + b'"}'
    assert len(body) == MAX_BODY_BYTES
    assert web.client.post("/api/chat", content=body, headers=JSON).status_code == 422


# --- AC26: rate limit ---


def test_rate_limiter_token_bucket():
    now = [0.0]
    limiter = RateLimiter(10, clock=lambda: now[0])
    assert [limiter.take("a") for _ in range(10)] == [0.0] * 10
    wait = limiter.take("a")
    assert wait == pytest.approx(6.0)
    assert limiter.take("b") == 0.0  # each client has its own bucket
    now[0] += 6.0
    assert limiter.take("a") == 0.0
    assert limiter.take("a") > 0


def test_rate_limiter_caps_clients_and_evicts_the_least_recently_used():
    limiter = RateLimiter(1, clock=lambda: 0.0, max_clients=3)
    for client in ("a", "b", "c"):
        limiter.take(client)
    limiter.take("a")  # "a" is now the most recently used
    limiter.take("d")
    assert len(limiter) == 3
    assert "b" not in limiter
    assert all(client in limiter for client in ("a", "c", "d"))


def test_rate_limit_over_http_returns_429_with_retry_after():
    web = make_web(settings=web_settings(web_rate_limit_per_minute=2))
    assert web.chat("/state GA").status_code == 200
    assert web.chat("/state GA").status_code == 200
    limited = web.chat("/state GA")
    assert limited.status_code == 429
    assert limited.headers["retry-after"] == "30"
    assert limited.json() == {"error": "Too many requests. Please wait and try again."}
    web.clock.advance(30)
    assert web.chat("/state GA").status_code == 200


def test_rate_limit_ignores_x_forwarded_for():
    web = make_web(settings=web_settings(web_rate_limit_per_minute=1))
    assert web.chat("/state GA").status_code == 200
    spoofed = web.client.post(
        "/api/chat",
        json={"state": None, "pending_situation": None, "message": "/state GA"},
        headers={"x-forwarded-for": "10.9.8.7"},
    )
    assert spoofed.status_code == 429


def test_rate_limit_does_not_apply_to_the_page():
    web = make_web(settings=web_settings(web_rate_limit_per_minute=1))
    for _ in range(3):
        assert web.client.get("/").status_code == 200


def test_web_setting_defaults():
    settings = Settings(_env_file=None)
    assert settings.web_rate_limit_per_minute == 10
    assert settings.web_max_concurrent_answers == 2
    assert settings.allowed_hosts == ["127.0.0.1", "localhost"]
    assert settings.ollama_allow_remote_http is False


# --- AC27: concurrency ---


def test_no_free_answer_slot_within_the_wait_gives_503():
    web = make_web(settings=web_settings(web_max_concurrent_answers=1), slot_wait_seconds=0.05)
    slots = web.app.state.answer_slots
    assert slots.acquire(timeout=0)
    try:
        response = web.chat("/state GA")
    finally:
        slots.release()
    assert response.status_code == 503
    assert response.json() == {"error": "The server is busy. Please try again in a moment."}
    assert web.chat("/state GA").status_code == 200


# --- AC28: trusted hosts and origin ---


def test_untrusted_host_is_refused():
    web = make_web()
    response = web.client.get("/", headers={"host": "evil.test"})
    assert response.status_code == 400
    assert "evil.test" not in response.text


def test_cross_origin_post_is_refused():
    web = make_web()
    for origin in ("http://evil.test", "null", "https://testserver"):
        response = web.client.post(
            "/api/chat",
            json={"state": None, "pending_situation": None, "message": "/state GA"},
            headers={"origin": origin},
        )
        assert response.status_code == 403
        assert response.json() == {"error": "The request was refused."}
    assert web.provider.calls == []


def test_same_origin_and_no_origin_are_allowed():
    web = make_web()
    body = {"state": None, "pending_situation": None, "message": "/state GA"}
    same = web.client.post("/api/chat", json=body, headers={"origin": "http://testserver"})
    assert same.status_code == 200
    assert web.client.post("/api/chat", json=body).status_code == 200


# --- Milestone 8 AC25: /api/health has its own rate bucket ---


def test_using_up_the_chat_bucket_does_not_limit_health():
    web = make_web(settings=web_settings(web_rate_limit_per_minute=2))
    assert web.chat("/state GA").status_code == 200
    assert web.chat("/state GA").status_code == 200
    assert web.chat("/state GA").status_code == 429
    assert web.client.get("/api/health").status_code == 200


def test_using_up_the_health_bucket_does_not_limit_chat():
    web = make_web(settings=web_settings(web_rate_limit_per_minute=2))
    assert web.client.get("/api/health").status_code == 200
    assert web.client.get("/api/health").status_code == 200
    assert web.client.get("/api/health").status_code == 429
    assert web.chat("/state GA").status_code == 200


def test_the_health_bucket_returns_429_with_retry_after_and_refills():
    web = make_web(settings=web_settings(web_rate_limit_per_minute=2))
    for _ in range(2):
        assert web.client.get("/api/health").status_code == 200
    limited = web.client.get("/api/health")
    assert limited.status_code == 429
    assert limited.headers["retry-after"] == "30"
    assert limited.json() == {"error": "Too many requests. Please wait and try again."}
    web.clock.advance(30)
    assert web.client.get("/api/health").status_code == 200


def test_both_buckets_use_the_one_rate_setting():
    web = make_web(settings=web_settings(web_rate_limit_per_minute=7))
    chat_bucket = web.app.state.rate_limiter
    health_bucket = web.app.state.health_rate_limiter
    assert chat_bucket is not health_bucket
    assert chat_bucket.capacity == health_bucket.capacity == 7.0
