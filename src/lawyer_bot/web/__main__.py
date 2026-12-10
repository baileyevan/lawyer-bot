"""Run the web chat locally.

    uv run --extra embed python -m lawyer_bot.web [--host 127.0.0.1] [--port 8000]

Then open http://127.0.0.1:8000 in a browser. Nothing is saved: the conversation lives
only in the open page. There is no authentication, so keep the default loopback address
unless you mean to let other machines use the answering model.

Needs the database, the embedding model (uv sync --extra embed) and the answering model
from the settings (Ollama by default). An unreachable answering model only warns; each
answer then gets a fixed error decline until it is back.

Exit codes: 0 ok; 1 database unreachable or without tables; 2 bad settings (including a
"*" or an empty list in WEB_ALLOWED_HOSTS), missing
`embed` extra, missing ANTHROPIC_API_KEY, an embedding model whose dimension does not fit
the database, or a refused OLLAMA_BASE_URL.
"""

import argparse
import ipaddress
import sys
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from lawyer_bot.answering import ChatProvider, LlmError
from lawyer_bot.config import Settings
from lawyer_bot.db import DatabaseError, _settings_error
from lawyer_bot.embedding import Embedder, EmbeddingSetupError
from lawyer_bot.web.app import create_app
from lawyer_bot.web.services import Services, build_services

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
NO_AUTH_WARNING = (
    "warning: listening on a non-loopback address; the server has no authentication, so "
    "anyone who can reach it can use it"
)
WILDCARD_HOSTS_ERROR = (
    'WEB_ALLOWED_HOSTS must list host names; "*" would accept any Host header and undo the '
    "DNS-rebinding guard"
)
MODEL_DOWN_WARNING = (
    "warning: the answering model is not reachable; answers will fail until it is back"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lawyer_bot.web",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="address to listen on")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="port to listen on")
    return parser


def is_loopback(host: str) -> bool:
    if host.strip().lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip().strip("[]")).is_loopback
    except ValueError:
        return False


def _stderr(message: str) -> None:
    print(message, file=sys.stderr)


def _uvicorn_run(app: Any, **options: Any) -> None:
    import uvicorn

    uvicorn.run(app, **options)


def main(
    argv: list[str] | None = None,
    *,
    build_fn: Callable[..., Services] = build_services,
    embedder_factory: Callable[[Settings], Embedder] | None = None,
    provider: ChatProvider | None = None,
    run_fn: Callable[..., None] = _uvicorn_run,
) -> int:
    """Start the server. `build_fn`, `embedder_factory`, `provider` and `run_fn` let tests
    run the startup offline without serving."""
    args = _parser().parse_args(argv)
    if not is_loopback(args.host):
        _stderr(NO_AUTH_WARNING)
    try:
        settings = Settings()
        if not settings.allowed_hosts or any("*" in host for host in settings.allowed_hosts):
            _stderr(f"error: {WILDCARD_HOSTS_ERROR}")
            return 2
        services = build_fn(settings, embedder_factory=embedder_factory, provider=provider)
    except ValidationError as exc:
        _stderr(f"error: {_settings_error(exc)}")
        return 2
    except (EmbeddingSetupError, LlmError) as exc:
        _stderr(f"error: {exc}")
        return 2
    except DatabaseError as exc:
        _stderr(f"error: {exc}")
        return 1
    try:
        if services.ping is not None:
            try:
                services.ping()
            except Exception:  # only a warning: the server still starts (AC4)
                _stderr(MODEL_DOWN_WARNING)
        app = create_app(settings, services)
        shown = f"[{args.host}]" if ":" in args.host else args.host
        _stderr(f"Lawyer Bot web chat: http://{shown}:{args.port} (Ctrl+C stops it)")
        run_fn(
            app,
            host=args.host,
            port=args.port,
            access_log=False,
            server_header=False,
            proxy_headers=False,
        )
    except KeyboardInterrupt:
        _stderr("")
    finally:
        services.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
