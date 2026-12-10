"""A polite HTTP client for bulk downloads.

Requests are spaced at least `min_interval` seconds apart, carry a fixed User-Agent with
no personal details, are retried with backoff on 429/5xx (honouring Retry-After), and
only go to HTTPS hosts on an allow list, including after redirects.
"""

import email.utils
import hashlib
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from lawyer_bot import __version__
from lawyer_bot.ingest.errors import IngestError

USER_AGENT = f"lawyer-bot-ingest/{__version__}"
DEFAULT_ALLOWED_HOSTS = ("archive.org",)
MAX_REDIRECTS = 5
MAX_RETRY_AFTER_SECONDS = 120.0
CHUNK_SIZE = 1024 * 1024


class NetworkError(IngestError):
    """A request failed after all retries, or was refused."""


class _Retryable(Exception):
    def __init__(self, reason: str, delay: float | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.delay = delay


def md5_file(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _retry_after_seconds(value: str | None, now: Callable[[], datetime]) -> float | None:
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return min(float(value), MAX_RETRY_AFTER_SECONDS)
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return min(max((when - now()).total_seconds(), 0.0), MAX_RETRY_AFTER_SECONDS)


class PoliteClient:
    """Wraps httpx.Client with spacing, retries and an HTTPS host allow list."""

    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        min_interval: float = 1.0,
        max_attempts: int = 3,
        backoff: float = 2.0,
        timeout: float = 60.0,
        allowed_hosts: tuple[str, ...] = DEFAULT_ALLOWED_HOSTS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._client = httpx.Client(
            transport=transport,
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
            follow_redirects=False,  # followed by hand, so each hop is checked and spaced
        )
        self.min_interval = min_interval
        self.max_attempts = max_attempts
        self.backoff = backoff
        self.allowed_hosts = allowed_hosts
        self._clock = clock
        self._sleep = sleep
        self._now = now
        self._last_request: float | None = None

    def __enter__(self) -> "PoliteClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    # --- public API ---

    def get_json(self, url: str) -> Any:
        def read(response: httpx.Response) -> Any:
            body = response.read()
            try:
                return json.loads(body)
            except ValueError as exc:
                raise NetworkError(f"{url} did not return valid JSON") from exc

        return self._with_retries(url, read)

    def download(self, url: str, dest: Path, md5: str) -> bool:
        """Download `url` to `dest`, verifying its md5.

        Returns False if `dest` already exists with the right md5 (nothing downloaded).
        The body goes to `<dest>.part`, which is renamed only after the md5 matches and
        removed on any failure, so no partial file is ever left behind.
        """
        expected = md5.lower()
        if dest.is_file() and md5_file(dest) == expected:
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")

        def write(response: httpx.Response) -> str:
            digest = hashlib.md5(usedforsecurity=False)
            with part.open("wb") as fh:
                for chunk in response.iter_bytes(CHUNK_SIZE):
                    fh.write(chunk)
                    digest.update(chunk)
            return digest.hexdigest()

        try:
            actual = self._with_retries(url, write)
            if actual != expected:
                raise IngestError(
                    f"md5 mismatch for {dest.name}: expected {expected}, got {actual}"
                )
            part.replace(dest)
        finally:
            part.unlink(missing_ok=True)
        return True

    # --- internals ---

    def _check_url(self, url: str) -> None:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        allowed = any(host == h or host.endswith("." + h) for h in self.allowed_hosts)
        if parts.scheme != "https" or not allowed:
            raise NetworkError(f"refusing to fetch {parts.scheme}://{host}: not an allowed host")

    def _wait_turn(self) -> None:
        if self._last_request is not None:
            wait = self.min_interval - (self._clock() - self._last_request)
            if wait > 0:
                self._sleep(wait)
        self._last_request = self._clock()

    def _with_retries[T](self, url: str, handle: Callable[[httpx.Response], T]) -> T:
        for attempt in range(1, self.max_attempts + 1):
            try:
                return self._attempt(url, handle)
            except _Retryable as exc:
                if attempt == self.max_attempts:
                    raise NetworkError(
                        f"giving up on {url} after {attempt} attempts: {exc.reason}"
                    ) from exc
                delay = self.backoff * 2 ** (attempt - 1)
                if exc.delay is not None:
                    delay = max(delay, exc.delay)
                self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    def _attempt[T](self, url: str, handle: Callable[[httpx.Response], T]) -> T:
        current = url
        for _ in range(MAX_REDIRECTS + 1):
            self._check_url(current)
            self._wait_turn()
            try:
                request = self._client.build_request("GET", current)
                response = self._client.send(request, stream=True)
            except httpx.TransportError as exc:
                raise _Retryable(type(exc).__name__) from exc
            try:
                status = response.status_code
                if response.is_redirect:
                    location = response.headers.get("Location")
                    if not location:
                        raise NetworkError(f"{current} redirected without a Location")
                    current = urljoin(current, location)
                    continue
                if status == 429 or status >= 500:
                    delay = _retry_after_seconds(response.headers.get("Retry-After"), self._now)
                    raise _Retryable(f"HTTP {status}", delay)
                if status != 200:
                    raise NetworkError(f"{current} returned HTTP {status}")
                try:
                    return handle(response)
                except httpx.TransportError as exc:
                    raise _Retryable(type(exc).__name__) from exc
            finally:
                response.close()
        raise NetworkError(f"too many redirects for {url}")
