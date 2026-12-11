"""Hardening for the web server: pure-ASGI middlewares, a rate limiter and fixed error
bodies (brief R5).

Nothing here logs, stores or echoes request content. Every error body is a fixed JSON
object, an unhandled exception becomes a generic 500 with only its class name logged, and
every response carries a strict Content-Security-Policy and related headers.
"""

import json
import logging
import math
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, MutableMapping, Sequence
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

logger = logging.getLogger("lawyer_bot.web")

MAX_BODY_BYTES = 32 * 1024
MAX_RATE_CLIENTS = 10_000
API_PREFIX = "/api/"
HEALTH_PATH = "/api/health"

CONTENT_SECURITY_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
    "connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)
SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("content-security-policy", CONTENT_SECURITY_POLICY),
    ("x-content-type-options", "nosniff"),
    ("x-frame-options", "DENY"),
    ("referrer-policy", "no-referrer"),
)

# Fixed error bodies. None of them repeats anything from the request.
ERROR_TEXTS: dict[int, str] = {
    400: "The request could not be read.",
    403: "The request was refused.",
    404: "Not found.",
    405: "Method not allowed.",
    413: "The request is too large.",
    415: "The request must be JSON.",
    422: "The request is not valid.",
    429: "Too many requests. Please wait and try again.",
    500: "Something went wrong on the server.",
    503: "The server is busy. Please try again in a moment.",
}


def error_body(status: int) -> dict[str, str]:
    return {"error": ERROR_TEXTS.get(status, ERROR_TEXTS[500])}


def error_response(status: int, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(error_body(status), status_code=status, headers=headers)


async def _send_error(send: Send, status: int, headers: Sequence[tuple[bytes, bytes]] = ()) -> None:
    body = json.dumps(error_body(status)).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                *headers,
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class SecurityHeadersMiddleware:
    """Adds the CSP and related headers to every response, and `Cache-Control: no-store`
    to the page and the API."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        no_store = path == "/" or path.startswith(API_PREFIX)

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() not in (b"cache-control", b"set-cookie")
                ]
                headers += [(k.encode(), v.encode()) for k, v in SECURITY_HEADERS]
                if no_store:
                    headers.append((b"cache-control", b"no-store"))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


class SafeErrorsMiddleware:
    """Turns any unhandled exception into a generic 500. Only the exception's class name is
    logged, and it is not re-raised, so no traceback (which could hold request content)
    reaches the server's loggers."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception as exc:  # the web boundary: nothing escapes (AC22)
            logger.error("unhandled exception: %s", type(exc).__name__)
            if not started:
                await _send_error(send, 500)


class BodyLimitMiddleware:
    """Refuses request bodies over `max_bytes` with 413, by Content-Length and by counting
    the streamed bytes, before anything parses them. A body within the limit is passed on
    unchanged."""

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        for name, value in scope.get("headers", []):
            if name.lower() == b"content-length":
                if not value.isdigit():
                    await _send_error(send, 400)
                    return
                if int(value) > self.max_bytes:
                    await _send_error(send, 413)
                    return
        chunks: list[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":
                return  # the client went away
            body = message.get("body", b"")
            size += len(body)
            if size > self.max_bytes:
                chunks.clear()
                await _send_error(send, 413)
                return
            chunks.append(body)
            if not message.get("more_body", False):
                break
        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": b"".join(chunks), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


class RateLimiter:
    """A token bucket per client address: `per_minute` tokens, refilled evenly. At most
    `max_clients` buckets are kept; the least recently used is evicted first."""

    def __init__(
        self,
        per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_clients: int = MAX_RATE_CLIENTS,
    ) -> None:
        if per_minute <= 0:
            raise ValueError("per_minute must be positive")
        self.capacity = float(per_minute)
        self.rate = per_minute / 60.0
        self.clock = clock
        self.max_clients = max_clients
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._buckets)

    def __contains__(self, client: str) -> bool:
        return client in self._buckets

    def take(self, client: str) -> float:
        """Take a token for `client`. Returns 0 when allowed, otherwise the seconds until a
        token is free."""
        now = self.clock()
        tokens, last = self._buckets.pop(client, (self.capacity, now))
        tokens = min(self.capacity, tokens + max(0.0, now - last) * self.rate)
        wait = 0.0
        if tokens >= 1.0:
            tokens -= 1.0
        else:
            wait = (1.0 - tokens) / self.rate
        self._buckets[client] = (tokens, now)
        while len(self._buckets) > self.max_clients:
            self._buckets.popitem(last=False)
        return wait


class RateLimitMiddleware:
    """Applies `limiter` to `/api/*`, keyed on the socket peer address only (no
    X-Forwarded-For). `/api/health` uses its own `health_limiter` when one is given, so
    health checks and chat requests never use up each other's tokens. Excess requests get
    429 with Retry-After."""

    def __init__(
        self, app: ASGIApp, limiter: RateLimiter, health_limiter: RateLimiter | None = None
    ) -> None:
        self.app = app
        self.limiter = limiter
        self.health_limiter = health_limiter if health_limiter is not None else limiter

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope.get("path", "").startswith(API_PREFIX):
            await self.app(scope, receive, send)
            return
        client = scope.get("client")
        host = client[0] if client else "unknown"
        limiter = self.health_limiter if scope.get("path") == HEALTH_PATH else self.limiter
        wait = limiter.take(host)
        if wait > 0:
            retry_after = str(max(1, math.ceil(wait))).encode("ascii")
            await _send_error(send, 429, [(b"retry-after", retry_after)])
            return
        await self.app(scope, receive, send)


def same_origin(request: Request) -> bool:
    """True when the request has no Origin header or its Origin is this server's own."""
    origin = request.headers.get("origin")
    if origin is None:
        return True
    host = request.headers.get("host", "")
    return origin.lower() == f"{request.url.scheme}://{host}".lower()


def install_error_handlers(app: FastAPI) -> None:
    """Fixed bodies for HTTP errors and validation errors (FastAPI's default 422 echoes
    the input)."""

    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        allow = {k: v for k, v in (exc.headers or {}).items() if k.lower() == "allow"}
        return error_response(exc.status_code, allow or None)

    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response(422)

    app.add_exception_handler(StarletteHTTPException, http_error)
    app.add_exception_handler(RequestValidationError, validation_error)
