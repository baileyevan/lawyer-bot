"""Milestone 6 AC1-AC4: the Ollama and Anthropic providers over httpx.MockTransport."""

import json

import httpx
import pytest

from lawyer_bot.answering import llm
from lawyer_bot.answering.llm import (
    ANTHROPIC_URL,
    AnthropicProvider,
    ChatMessage,
    LlmError,
    OllamaProvider,
    get_provider,
)
from lawyer_bot.config import Settings

FAKE_KEY = "sk-ant-test-NOT-A-REAL-KEY-42"
SENTINEL = "SENTINEL-USER-MESSAGE-jane-doe-acct-1234"
BODY_SECRET = "BODY-SECRET-TEXT"
MESSAGES = [ChatMessage("user", SENTINEL)]


class Recorder:
    """A MockTransport handler that returns scripted responses and records requests."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.responses[min(len(self.requests) - 1, len(self.responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return item

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))

    def body(self, index: int = 0) -> dict:
        return json.loads(self.requests[index].content)


def ollama(recorder, **kw) -> OllamaProvider:
    return OllamaProvider(
        "http://localhost:11434", "qwen2:7b", client=recorder.client(), num_ctx=8192, **kw
    )


def anthropic(recorder, sleeps=None) -> AnthropicProvider:
    return AnthropicProvider(
        FAKE_KEY,
        "claude-haiku-5-5",
        client=recorder.client(),
        sleep=(sleeps.append if sleeps is not None else lambda s: None),
    )


def assert_safe(exc: LlmError) -> None:
    for text in (str(exc), repr(exc)):
        assert FAKE_KEY not in text
        assert SENTINEL not in text
        assert BODY_SECRET not in text
        assert "system prompt" not in text


# --- AC1, AC2: Ollama ---


def test_ollama_request_shape():
    recorder = Recorder(httpx.Response(200, json={"message": {"content": '{"a": 1}'}}))
    provider = ollama(recorder)
    assert provider.complete("system prompt", MESSAGES, max_tokens=300) == '{"a": 1}'
    request = recorder.requests[0]
    assert request.method == "POST"
    assert str(request.url) == "http://localhost:11434/api/chat"
    body = recorder.body()
    assert body["model"] == "qwen2:7b"
    assert body["stream"] is False
    assert body["format"] == "json"
    assert body["options"]["temperature"] == 0
    assert body["options"]["num_ctx"] == 8192
    assert body["options"]["num_predict"] == 300
    assert body["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": SENTINEL},
    ]


def test_ollama_base_url_trailing_slash():
    recorder = Recorder(httpx.Response(200, json={"message": {"content": "x"}}))
    OllamaProvider("http://h:1/", "m", client=recorder.client()).complete(
        "s", MESSAGES, max_tokens=1
    )
    assert str(recorder.requests[0].url) == "http://h:1/api/chat"


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (
            httpx.ConnectError(f"refused {SENTINEL}"),
            "the answering model at http://localhost:11434 is not reachable; start Ollama",
        ),
        (
            httpx.ReadTimeout(f"timeout {SENTINEL}"),
            "the answering model at http://localhost:11434 did not answer within 120 s",
        ),
        (
            httpx.Response(404, json={"error": f"model not found {BODY_SECRET}"}),
            "Ollama has no model 'qwen2:7b'; run: ollama pull qwen2:7b",
        ),
        (
            httpx.Response(500, text=BODY_SECRET),
            "Ollama at http://localhost:11434 returned HTTP 500",
        ),
        (httpx.Response(200, text=f"not json {BODY_SECRET}"), "not valid JSON"),
        (httpx.Response(200, json=[BODY_SECRET]), "unexpected shape"),
        (httpx.Response(200, json={"message": {"content": "  "}}), "empty reply"),
        (httpx.Response(200, json={"message": None}), "empty reply"),
    ],
)
def test_ollama_failures_raise_safe_llm_errors(response, message):
    provider = ollama(Recorder(response))
    with pytest.raises(LlmError) as exc_info:
        provider.complete("system prompt", MESSAGES, max_tokens=10)
    assert message in str(exc_info.value)
    assert_safe(exc_info.value)


def test_ollama_error_hides_credentials_in_base_url():
    recorder = Recorder(httpx.ConnectError("refused"))
    provider = OllamaProvider("http://user:pw-secret@h:9/x", "m", client=recorder.client())
    with pytest.raises(LlmError) as exc_info:
        provider.complete("s", MESSAGES, max_tokens=1)
    assert "pw-secret" not in str(exc_info.value)
    assert "http://h:9" in str(exc_info.value)


def test_ollama_timeout_is_the_setting():
    recorder = Recorder(httpx.Response(200, json={"message": {"content": "x"}}))
    ollama(recorder, timeout_seconds=7).complete("s", MESSAGES, max_tokens=1)
    timeout = recorder.requests[0].extensions["timeout"]
    assert timeout["read"] == 7


# --- AC1, AC3: Anthropic ---


def ok_anthropic(*texts):
    return httpx.Response(
        200,
        json={
            "content": [
                *({"type": "text", "text": t} for t in texts),
                {"type": "tool_use", "id": "x", "name": "n", "input": {}},
            ]
        },
    )


def test_anthropic_request_shape():
    recorder = Recorder(ok_anthropic('{"a":', " 1}"))
    provider = anthropic(recorder)
    messages = [*MESSAGES, ChatMessage("assistant", "x"), ChatMessage("user", "y")]
    assert provider.complete("system prompt", messages, max_tokens=500) == '{"a": 1}'
    request = recorder.requests[0]
    assert str(request.url) == ANTHROPIC_URL == "https://api.anthropic.com/v1/messages"
    assert request.headers["x-api-key"] == FAKE_KEY
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert request.headers["content-type"] == "application/json"
    assert recorder.body() == {
        "model": "claude-haiku-5-5",
        "max_tokens": 500,
        "system": "system prompt",
        "messages": [
            {"role": "user", "content": SENTINEL},
            {"role": "assistant", "content": "x"},
            {"role": "user", "content": "y"},
        ],
        "temperature": 0,
    }


@pytest.mark.parametrize("status", [429, 500, 503, 529])
def test_anthropic_retries_twice_with_retry_after_capped(status):
    sleeps = []
    recorder = Recorder(
        httpx.Response(status, headers={"retry-after": "3"}, text=BODY_SECRET),
        httpx.Response(status, headers={"retry-after": "60"}, text=BODY_SECRET),
        ok_anthropic("done"),
    )
    assert anthropic(recorder, sleeps).complete("s", MESSAGES, max_tokens=5) == "done"
    assert len(recorder.requests) == 3
    assert sleeps == [3.0, 10.0]


def test_anthropic_backs_off_from_one_second_without_retry_after():
    sleeps = []
    recorder = Recorder(httpx.Response(529), httpx.Response(529), httpx.Response(529))
    with pytest.raises(LlmError, match="busy or rate-limited") as exc_info:
        anthropic(recorder, sleeps).complete("s", MESSAGES, max_tokens=5)
    assert len(recorder.requests) == 3  # one try and at most 2 retries
    assert sleeps == [1.0, 2.0]
    assert_safe(exc_info.value)


def test_anthropic_does_not_retry_other_statuses():
    recorder = Recorder(httpx.Response(400, text=BODY_SECRET))
    with pytest.raises(LlmError, match="HTTP 400"):
        anthropic(recorder).complete("s", MESSAGES, max_tokens=5)
    assert len(recorder.requests) == 1


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(401, text=BODY_SECRET), "Anthropic rejected the API key (401)"),
        (httpx.Response(403, text=BODY_SECRET), "Anthropic refused the request (403)"),
        (httpx.Response(404, text=BODY_SECRET), "Anthropic has no model 'claude-haiku-5-5'"),
        (httpx.Response(502, text=BODY_SECRET), "Anthropic returned HTTP 502"),
        (httpx.ConnectError(f"no {FAKE_KEY}"), "Anthropic's API is not reachable"),
        (httpx.ReadTimeout(f"slow {SENTINEL}"), "Anthropic did not answer within 120 s"),
        (httpx.Response(200, text=BODY_SECRET), "not valid JSON"),
        (httpx.Response(200, json={"content": []}), "empty reply"),
        (httpx.Response(200, json={"content": "text"}), "empty reply"),
    ],
)
def test_anthropic_failures_raise_safe_llm_errors(response, message):
    with pytest.raises(LlmError) as exc_info:
        anthropic(Recorder(response)).complete("system prompt", MESSAGES, max_tokens=5)
    assert message in str(exc_info.value)
    assert_safe(exc_info.value)


def test_anthropic_repr_has_no_key():
    provider = anthropic(Recorder(ok_anthropic("x")))
    assert FAKE_KEY not in repr(provider) and FAKE_KEY not in str(provider)


def test_anthropic_url_is_a_constant_not_a_setting():
    assert not any(
        "anthropic_base" in name or "anthropic_url" in name for name in Settings.model_fields
    )
    assert llm.ANTHROPIC_URL.startswith("https://api.anthropic.com/")


# --- AC1: get_provider ---


def settings(**values) -> Settings:
    return Settings(_env_file=None, **values)


def test_get_provider_ollama_from_settings():
    provider = get_provider(
        settings(ollama_model="m:1", ollama_num_ctx=4096, llm_timeout_seconds=9)
    )
    assert isinstance(provider, OllamaProvider)
    assert provider.model == "m:1" and provider.num_ctx == 4096
    provider.close()


def test_get_provider_anthropic_from_settings(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    recorder = Recorder(ok_anthropic("x"))
    provider = get_provider(
        settings(llm_provider="anthropic", anthropic_api_key=FAKE_KEY),
        client=recorder.client(),
    )
    assert isinstance(provider, AnthropicProvider)
    provider.complete("s", MESSAGES, max_tokens=1)
    assert recorder.requests[0].headers["x-api-key"] == FAKE_KEY


# --- Milestone 7 AC31: replies are read with a byte cap ---


class ChunkStream(httpx.SyncByteStream):
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.read = 0

    def __iter__(self):
        for chunk in self.chunks:
            self.read += 1
            yield chunk


def big_chunks(total: int, size: int = 64 * 1024):
    sent = 0
    while sent < total:
        piece = min(size, total - sent)
        yield b"a" * piece
        sent += piece


@pytest.mark.parametrize("make", ["ollama", "anthropic"])
def test_reply_over_1_mib_raises_a_fixed_error(make):
    stream = ChunkStream(big_chunks(4 * llm.MAX_RESPONSE_BYTES))
    recorder = Recorder(httpx.Response(200, stream=stream))
    provider = ollama(recorder) if make == "ollama" else anthropic(recorder)
    with pytest.raises(LlmError) as exc_info:
        provider.complete("system prompt", MESSAGES, max_tokens=10)
    assert "larger than 1 MiB" in str(exc_info.value)
    assert_safe(exc_info.value)
    # Reading stopped soon after the cap: the rest of the body was never read.
    assert stream.read <= llm.MAX_RESPONSE_BYTES // (64 * 1024) + 1


@pytest.mark.parametrize("make", ["ollama", "anthropic"])
def test_declared_length_over_1_mib_is_refused_before_reading(make):
    stream = ChunkStream([b"{}"])
    headers = {"content-length": str(llm.MAX_RESPONSE_BYTES + 1)}
    recorder = Recorder(httpx.Response(200, headers=headers, stream=stream))
    provider = ollama(recorder) if make == "ollama" else anthropic(recorder)
    with pytest.raises(LlmError, match="larger than 1 MiB"):
        provider.complete("s", MESSAGES, max_tokens=1)
    assert stream.read == 0


def test_reply_of_exactly_1_mib_is_read():
    content = json.dumps({"message": {"content": "ok"}}).encode()
    body = content + b" " * (llm.MAX_RESPONSE_BYTES - len(content))
    assert len(body) == llm.MAX_RESPONSE_BYTES
    recorder = Recorder(httpx.Response(200, stream=ChunkStream([body[:500_000], body[500_000:]])))
    assert ollama(recorder).complete("s", MESSAGES, max_tokens=1) == "ok"


def test_anthropic_retry_statuses_still_work_with_streaming():
    sleeps = []
    recorder = Recorder(httpx.Response(529, headers={"retry-after": "2"}), ok_anthropic("fine"))
    assert anthropic(recorder, sleeps).complete("s", MESSAGES, max_tokens=1) == "fine"
    assert sleeps == [2.0]


# --- AC32: owned clients ignore the environment ---


def test_owned_clients_do_not_trust_the_environment(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:9")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:9")
    monkeypatch.setenv("SSL_CERT_FILE", "/nonexistent/ca.pem")
    for provider in (
        OllamaProvider("http://localhost:11434", "m"),
        AnthropicProvider(FAKE_KEY, "claude-haiku-5-5"),
    ):
        assert provider._client.trust_env is False
        provider.close()


# --- ping() ---


def test_ollama_ping_gets_api_tags_with_a_short_timeout():
    recorder = Recorder(httpx.Response(200, json={"models": []}))
    ollama(recorder).ping()
    request = recorder.requests[0]
    assert request.method == "GET" and str(request.url) == "http://localhost:11434/api/tags"
    assert request.extensions["timeout"]["read"] == llm.PING_TIMEOUT_SECONDS


@pytest.mark.parametrize(
    "response",
    [httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), httpx.Response(500)],
)
def test_ollama_ping_failures_raise_llm_error(response):
    with pytest.raises(LlmError) as exc_info:
        ollama(Recorder(response)).ping()
    assert_safe(exc_info.value)


def test_anthropic_ping_makes_no_request():
    recorder = Recorder(ok_anthropic("x"))
    anthropic(recorder).ping()
    assert recorder.requests == []


# --- AC33: OLLAMA_BASE_URL checks ---


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:11434",
        "http://LOCALHOST:11434",
        "http://127.0.0.1:11434",
        "http://127.8.9.10:11434",
        "http://[::1]:11434",
        "https://ollama.example.test",
        "https://10.1.2.3:11434",
    ],
)
def test_allowed_ollama_urls(url):
    warnings = []
    provider = get_provider(settings(ollama_base_url=url), warn=warnings.append)
    assert isinstance(provider, OllamaProvider) and warnings == []
    provider.close()


@pytest.mark.parametrize(
    "url",
    ["ftp://localhost:11434", "file:///tmp/x", "localhost:11434", "http://", "javascript:x"],
)
def test_ollama_url_must_be_http_or_https(url):
    with pytest.raises(LlmError) as exc_info:
        get_provider(settings(ollama_base_url=url))
    assert str(exc_info.value) == llm.OLLAMA_URL_TEXT


@pytest.mark.parametrize(
    "url", ["http://10.1.2.3:11434", "http://ollama.example.test", "http://user:pw@192.168.0.9"]
)
def test_remote_plain_http_is_refused_without_the_override(url):
    with pytest.raises(LlmError) as exc_info:
        get_provider(settings(ollama_base_url=url))
    assert str(exc_info.value) == llm.OLLAMA_REMOTE_HTTP_TEXT
    assert "pw" not in str(exc_info.value) and "10.1.2.3" not in str(exc_info.value)


def test_remote_plain_http_with_the_override_only_warns():
    warnings = []
    provider = get_provider(
        settings(ollama_base_url="http://10.1.2.3:11434", ollama_allow_remote_http=True),
        warn=warnings.append,
    )
    assert isinstance(provider, OllamaProvider)
    assert warnings == [llm.OLLAMA_REMOTE_HTTP_WARNING]
    provider.close()


def test_anthropic_ignores_the_ollama_url(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    provider = get_provider(
        settings(llm_provider="anthropic", anthropic_api_key=FAKE_KEY, ollama_base_url="ftp://x")
    )
    assert isinstance(provider, AnthropicProvider)
    provider.close()
