"""The FastAPI app: the chat page, its two static files and the JSON API (brief R22).

The server keeps no conversation. Each `POST /api/chat` carries the browser's state (the
chosen state and any pending Intake situation); the server rebuilds a `Conversation`
from it, handles one message and returns the new state. All routing, Intake and decline
logic stays in `answering.conversation`, and every answer passes `Answerer`'s checks.
"""

import json
import threading
import time
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from lawyer_bot.answering import Answerer, Conversation
from lawyer_bot.answering.conversation import ConversationState
from lawyer_bot.answering.states import jurisdiction
from lawyer_bot.config import Settings
from lawyer_bot.web.page import render_page, static_text
from lawyer_bot.web.schemas import ChatRequest, chat_response, notice_response
from lawyer_bot.web.security import (
    BodyLimitMiddleware,
    RateLimiter,
    RateLimitMiddleware,
    SafeErrorsMiddleware,
    SecurityHeadersMiddleware,
    error_response,
    install_error_handlers,
    same_origin,
)
from lawyer_bot.web.services import Services

CHOOSE_STATE_TEXT = "Choose your state from the list first."
# Messages a client without a state may send; anything else gets CHOOSE_STATE_TEXT.
NO_STATE_COMMANDS = ("/state", "/new")
SLOT_WAIT_SECONDS = 1.0
STATIC_FILES: dict[str, str] = {
    "app.js": "text/javascript; charset=utf-8",
    "style.css": "text/css; charset=utf-8",
}


class _Busy(Exception):
    """No answer slot came free in time."""


def _is_json(request: Request) -> bool:
    content_type = request.headers.get("content-type", "")
    return content_type.split(";", 1)[0].strip().lower() == "application/json"


def _turn(services: Services, body: ChatRequest) -> dict[str, Any]:
    """One chat turn, run in a worker thread."""
    if body.state is None:
        command = body.message.strip().partition(" ")[0].lower()
        if command not in NO_STATE_COMMANDS:
            # Without a state, free text is never read as a state ("hi", "me", "ok").
            return notice_response(CHOOSE_STATE_TEXT)
    place = jurisdiction(body.state) if body.state is not None else None
    saved = ConversationState(state=place, pending_situation=body.pending_situation)
    conversation = Conversation.from_state(
        Answerer(services.search_fn, services.provider), saved, state_by_command=True
    )
    reply = conversation.send(body.message)
    return chat_response(reply, conversation.export_state())


def create_app(
    settings: Settings,
    services: Services,
    *,
    clock: Callable[[], float] = time.monotonic,
    slot_wait_seconds: float = SLOT_WAIT_SECONDS,
) -> FastAPI:
    """The app. `clock` drives the rate limiter, so tests can control time."""
    app = FastAPI(
        title="Lawyer Bot",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    install_error_handlers(app)
    page = render_page()
    static = {name: static_text(name) for name in STATIC_FILES}
    slots = threading.BoundedSemaphore(settings.web_max_concurrent_answers)
    limiter = RateLimiter(settings.web_rate_limit_per_minute, clock=clock)
    # /api/health has its own bucket with the same limit, so polling it never blocks chat.
    health_limiter = RateLimiter(settings.web_rate_limit_per_minute, clock=clock)
    app.state.answer_slots = slots
    app.state.rate_limiter = limiter
    app.state.health_rate_limiter = health_limiter

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        return HTMLResponse(page)

    @app.get("/static/{name}", include_in_schema=False)
    def static_file(name: str) -> Response:
        if name not in STATIC_FILES:
            return error_response(404)
        return Response(static[name], media_type=STATIC_FILES[name])

    @app.get("/api/health")
    def health() -> JSONResponse:
        report = services.health()
        return JSONResponse(report, status_code=200 if report.get("status") == "ok" else 503)

    def answer(body: ChatRequest) -> dict[str, Any]:
        if not slots.acquire(timeout=slot_wait_seconds):
            raise _Busy
        try:
            return _turn(services, body)
        finally:
            slots.release()

    @app.post("/api/chat")
    async def chat(request: Request) -> JSONResponse:
        if not same_origin(request):
            return error_response(403)
        if not _is_json(request):
            return error_response(415)
        raw = await request.body()
        try:
            body = ChatRequest.model_validate(json.loads(raw))
        except (ValueError, RecursionError, ValidationError):  # bad JSON, too deep, bad field
            return error_response(422)
        try:
            result = await run_in_threadpool(answer, body)
        except _Busy:
            return error_response(503)
        return JSONResponse(result)

    # Added last runs first: headers, then safe errors, hosts, rate limit, body limit.
    app.add_middleware(BodyLimitMiddleware)
    app.add_middleware(RateLimitMiddleware, limiter=limiter, health_limiter=health_limiter)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts, www_redirect=False
    )
    app.add_middleware(SafeErrorsMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)
    return app
