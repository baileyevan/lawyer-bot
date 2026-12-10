"""The answering model behind one small interface (brief R6): Ollama or Anthropic over httpx.

Every failure raises `LlmError` with a fixed message that is safe to show. It never holds
the API key, the prompt, the user's message or the response body.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import httpx

from lawyer_bot.config import Settings

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"  # a constant: no setting redirects the key
ANTHROPIC_VERSION = "2023-06-01"
CONNECT_TIMEOUT_SECONDS = 10.0
RETRY_STATUSES = frozenset({429, 500, 503, 529})
MAX_RETRIES = 2
MAX_RETRY_AFTER_SECONDS = 10.0
BACKOFF_START_SECONDS = 1.0


class LlmError(Exception):
    """The answering model failed. The message is fixed and safe to print."""


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["user", "assistant"]
    content: str


class ChatProvider(Protocol):
    def complete(self, system: str, messages: Sequence[ChatMessage], *, max_tokens: int) -> str: ...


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


def _json(response: httpx.Response, who: str) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError:
        raise LlmError(f"{who} returned a reply that is not valid JSON") from None
    if not isinstance(data, dict):
        raise LlmError(f"{who} returned a reply in an unexpected shape")
    return data


class _HttpProvider:
    def __init__(self, client: httpx.Client | None, timeout_seconds: float) -> None:
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client()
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
            response = self._client.post(
                f"{self.base_url}/api/chat", json=body, timeout=self._timeout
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
        data = _json(response, "Ollama")
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise LlmError("Ollama returned an empty reply")
        return content


def _retry_after(response: httpx.Response, attempt: int) -> float:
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

    def _post(self, body: dict[str, Any]) -> httpx.Response:
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        try:
            return self._client.post(
                ANTHROPIC_URL, json=body, headers=headers, timeout=self._timeout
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
        data = _json(response, "Anthropic")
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


def get_provider(
    settings: Settings, *, client: httpx.Client | None = None
) -> OllamaProvider | AnthropicProvider:
    """The provider for `settings.answering_model`. Builds no connection yet."""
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
    return OllamaProvider(
        settings.ollama_base_url,
        model,
        num_ctx=settings.ollama_num_ctx,
        timeout_seconds=settings.llm_timeout_seconds,
        client=client,
    )
