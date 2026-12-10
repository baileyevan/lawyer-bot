"""The answering model behind one small interface (brief R6): Ollama or Anthropic over httpx.

Every failure raises `LlmError` with a fixed message that is safe to show. It never holds
the API key, the prompt, the user's message or the response body.

Replies are read as a stream and refused past MAX_RESPONSE_BYTES, so a misbehaving server
cannot fill memory. Provider-owned clients ignore proxy and CA environment variables
(`trust_env=False`), so the environment cannot redirect the API key or the prompts.
"""

import ipaddress
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import httpx

from lawyer_bot.config import Settings

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"  # a constant: no setting redirects the key
ANTHROPIC_VERSION = "2023-06-01"
CONNECT_TIMEOUT_SECONDS = 10.0
PING_TIMEOUT_SECONDS = 3.0
RETRY_STATUSES = frozenset({429, 500, 503, 529})
MAX_RETRIES = 2
MAX_RETRY_AFTER_SECONDS = 10.0
BACKOFF_START_SECONDS = 1.0
MAX_RESPONSE_BYTES = 1024 * 1024
TOO_LARGE_TEXT = "{who} returned a reply larger than 1 MiB"
OLLAMA_URL_TEXT = "OLLAMA_BASE_URL must be an http:// or https:// address with a host"
OLLAMA_REMOTE_HTTP_TEXT = (
    "OLLAMA_BASE_URL uses plain http to another machine, which sends prompts unencrypted; "
    "use https, or set OLLAMA_ALLOW_REMOTE_HTTP=true to accept that"
)
OLLAMA_REMOTE_HTTP_WARNING = (
    "warning: OLLAMA_BASE_URL uses plain http to another machine; prompts travel unencrypted"
)


class LlmError(Exception):
    """The answering model failed. The message is fixed and safe to print."""


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["user", "assistant"]
    content: str


class ChatProvider(Protocol):
    def complete(self, system: str, messages: Sequence[ChatMessage], *, max_tokens: int) -> str: ...


@dataclass(frozen=True)
class _Reply:
    """A provider's HTTP reply, read in full (at most MAX_RESPONSE_BYTES)."""

    status_code: int
    headers: httpx.Headers
    body: bytes

    @property
    def is_success(self) -> bool:
        return 200 <= self.status_code < 300


def _timeout(read_seconds: float) -> httpx.Timeout:
    return httpx.Timeout(CONNECT_TIMEOUT_SECONDS, read=read_seconds)


def _origin(url: str) -> str:
    """scheme://host:port of a URL, without credentials, path or query."""
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, TypeError):
        return "the configured address"
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{parsed.host}{port}"


def _read_capped(response: httpx.Response, who: str) -> bytes:
    """The streamed body, or LlmError once it passes MAX_RESPONSE_BYTES. What was read
    of a larger body is not kept."""
    declared = response.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_RESPONSE_BYTES:
        raise LlmError(TOO_LARGE_TEXT.format(who=who))
    chunks: list[bytes] = []
    size = 0
    for chunk in response.iter_bytes():
        size += len(chunk)
        if size > MAX_RESPONSE_BYTES:
            chunks.clear()
            raise LlmError(TOO_LARGE_TEXT.format(who=who))
        chunks.append(chunk)
    return b"".join(chunks)


def _send(client: httpx.Client, method: str, url: str, who: str, **kwargs: Any) -> _Reply:
    """One request with a capped, streamed read. httpx errors pass through to the caller."""
    with client.stream(method, url, **kwargs) as response:
        body = _read_capped(response, who)
        return _Reply(response.status_code, response.headers, body)


def _json(body: bytes, who: str) -> dict[str, Any]:
    try:
        data = json.loads(body)
    except ValueError:
        raise LlmError(f"{who} returned a reply that is not valid JSON") from None
    if not isinstance(data, dict):
        raise LlmError(f"{who} returned a reply in an unexpected shape")
    return data


class _HttpProvider:
    def __init__(self, client: httpx.Client | None, timeout_seconds: float) -> None:
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(trust_env=False)
        self._timeout = _timeout(timeout_seconds)
        self._timeout_seconds = timeout_seconds

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class OllamaProvider(_HttpProvider):
    """A local model through Ollama's `/api/chat`, asked for JSON output."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        num_ctx: int = 8192,
        timeout_seconds: float = 120,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(client, timeout_seconds)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx

    def __repr__(self) -> str:
        return f"OllamaProvider(model={self.model!r})"

    def ping(self) -> None:
        """Check that Ollama answers (`GET /api/tags`, short timeout). Raises LlmError."""
        where = _origin(self.base_url)
        try:
            with self._client.stream(
                "GET", f"{self.base_url}/api/tags", timeout=httpx.Timeout(PING_TIMEOUT_SECONDS)
            ) as response:
                status = response.status_code
        except httpx.HTTPError:
            raise LlmError(f"the answering model at {where} is not reachable") from None
        if not 200 <= status < 300:
            raise LlmError(f"Ollama at {where} returned HTTP {status}")

    def complete(self, system: str, messages: Sequence[ChatMessage], *, max_tokens: int) -> str:
        where = _origin(self.base_url)
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                *({"role": m.role, "content": m.content} for m in messages),
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": max_tokens},
        }
        try:
            response = _send(
                self._client,
                "POST",
                f"{self.base_url}/api/chat",
                "Ollama",
                json=body,
                timeout=self._timeout,
            )
        except httpx.TimeoutException:
            raise LlmError(
                f"the answering model at {where} did not answer within {self._timeout_seconds:g} s"
            ) from None
        except httpx.TransportError:
            raise LlmError(
                f"the answering model at {where} is not reachable; start Ollama"
            ) from None
        if response.status_code == 404:
            raise LlmError(f"Ollama has no model '{self.model}'; run: ollama pull {self.model}")
        if not response.is_success:
            raise LlmError(f"Ollama at {where} returned HTTP {response.status_code}")
        data = _json(response.body, "Ollama")
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise LlmError("Ollama returned an empty reply")
        return content


def _retry_after(response: _Reply, attempt: int) -> float:
    value = response.headers.get("retry-after", "")
    try:
        seconds = float(value)
    except ValueError:
        seconds = -1.0
    if seconds >= 0:
        return min(seconds, MAX_RETRY_AFTER_SECONDS)
    return min(BACKOFF_START_SECONDS * (2**attempt), MAX_RETRY_AFTER_SECONDS)


class AnthropicProvider(_HttpProvider):
    """Claude through the Messages API. The key is only ever a header value."""

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        timeout_seconds: float = 120,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(client, timeout_seconds)
        if not api_key.strip():
            raise LlmError("ANTHROPIC_API_KEY is empty")
        self._api_key = api_key
        self.model = model
        self._sleep = sleep

    def __repr__(self) -> str:
        return f"AnthropicProvider(model={self.model!r})"

    def ping(self) -> None:
        """No network call (it would spend tokens): only checks that a key is set."""
        if not self._api_key.strip():
            raise LlmError("ANTHROPIC_API_KEY is empty")

    def _post(self, body: dict[str, Any]) -> _Reply:
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        try:
            return _send(
                self._client,
                "POST",
                ANTHROPIC_URL,
                "Anthropic",
                json=body,
                headers=headers,
                timeout=self._timeout,
            )
        except httpx.TimeoutException:
            raise LlmError(f"Anthropic did not answer within {self._timeout_seconds:g} s") from None
        except httpx.TransportError:
            raise LlmError("Anthropic's API is not reachable") from None

    def complete(self, system: str, messages: Sequence[ChatMessage], *, max_tokens: int) -> str:
        body = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": 0,
        }
        attempt = 0
        while True:
            response = self._post(body)
            if response.status_code in RETRY_STATUSES and attempt < MAX_RETRIES:
                self._sleep(_retry_after(response, attempt))
                attempt += 1
                continue
            break
        status = response.status_code
        if status == 401:
            raise LlmError("Anthropic rejected the API key (401)")
        if status == 403:
            raise LlmError("Anthropic refused the request (403)")
        if status == 404:
            raise LlmError(f"Anthropic has no model '{self.model}' (404)")
        if status in RETRY_STATUSES:
            raise LlmError(f"Anthropic is busy or rate-limited (HTTP {status}); try again later")
        if not response.is_success:
            raise LlmError(f"Anthropic returned HTTP {status}")
        data = _json(response.body, "Anthropic")
        blocks = data.get("content")
        texts = [
            block["text"]
            for block in (blocks if isinstance(blocks, list) else [])
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ]
        text = "".join(texts)
        if not text.strip():
            raise LlmError("Anthropic returned an empty reply")
        return text


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_ollama_url(
    url: str, *, allow_remote_http: bool, warn: Callable[[str], None] | None = None
) -> None:
    """Refuse an OLLAMA_BASE_URL that is not http(s) with a host, or that is plain http to
    a host other than this machine unless `allow_remote_http` (then `warn` is called with a
    fixed warning instead). The messages are fixed: they never repeat the URL."""
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, TypeError):
        raise LlmError(OLLAMA_URL_TEXT) from None
    if parsed.scheme not in ("http", "https") or not parsed.host:
        raise LlmError(OLLAMA_URL_TEXT)
    if parsed.scheme == "http" and not _is_loopback(parsed.host):
        if not allow_remote_http:
            raise LlmError(OLLAMA_REMOTE_HTTP_TEXT)
        if warn is not None:
            warn(OLLAMA_REMOTE_HTTP_WARNING)


def get_provider(
    settings: Settings,
    *,
    client: httpx.Client | None = None,
    warn: Callable[[str], None] | None = None,
) -> OllamaProvider | AnthropicProvider:
    """The provider for `settings.answering_model`. Builds no connection yet. Raises
    LlmError for a refused OLLAMA_BASE_URL; `warn` receives the remote-http warning (the
    command lines print it to stderr; this package prints nothing)."""
    provider, model = settings.answering_model
    if provider == "anthropic":
        key = settings.anthropic_api_key
        if key is None:
            raise LlmError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic")
        return AnthropicProvider(
            key.get_secret_value(),
            model,
            timeout_seconds=settings.llm_timeout_seconds,
            client=client,
        )
    check_ollama_url(
        settings.ollama_base_url, allow_remote_http=settings.ollama_allow_remote_http, warn=warn
    )
    return OllamaProvider(
        settings.ollama_base_url,
        model,
        num_ctx=settings.ollama_num_ctx,
        timeout_seconds=settings.llm_timeout_seconds,
        client=client,
    )
