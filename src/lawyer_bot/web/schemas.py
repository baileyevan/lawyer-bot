"""The web API's request and response shapes (brief R5, R23).

The request is untrusted: extra fields are refused, lengths are capped and the state code
must be a real one. The response carries only what `Conversation` produced; citations and
links come from the retrieved Authorities, and a link survives only if `safe_link` passes.
"""

import re
import unicodedata
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

from lawyer_bot.answering.answer_types import Answer, CitedAuthority
from lawyer_bot.answering.conversation import MAX_MESSAGE_CHARS, ConversationState, Reply
from lawyer_bot.answering.states import STATE_NAMES, Jurisdiction
from lawyer_bot.retrieval.query import MAX_QUERY_CHARS

MAX_URL_CHARS = 2_048
# NUL, which Postgres text cannot hold, and lone surrogates, which cannot be encoded.
_UNSUPPORTED = re.compile("[\x00\ud800-\udfff]")

ReplyType = Literal["notice", "intake", "answer", "decline"]


class ChatRequest(BaseModel):
    """One chat turn: the client's state, any pending Intake situation, and the message."""

    model_config = ConfigDict(extra="forbid", strict=True)

    state: str | None = None
    pending_situation: str | None = Field(default=None, max_length=MAX_QUERY_CHARS)
    message: str = Field(max_length=MAX_MESSAGE_CHARS)

    @field_validator("state")
    @classmethod
    def _known_state(cls, value: str | None) -> str | None:
        if value is None:
            return None
        code = value.strip().upper()
        if code not in STATE_NAMES:
            raise ValueError("unknown state")
        return code

    @field_validator("message", "pending_situation")
    @classmethod
    def _encodable(cls, value: str | None) -> str | None:
        if value is not None and _UNSUPPORTED.search(value):
            raise ValueError("unsupported characters")
        return value


def safe_link(url: object) -> str | None:
    """The URL when it is an absolute http(s) address with a host, no credentials, no
    whitespace or control characters and at most MAX_URL_CHARS long; otherwise None."""
    if not isinstance(url, str) or not url or len(url) > MAX_URL_CHARS:
        return None
    if any(ch.isspace() or unicodedata.category(ch).startswith("C") for ch in url):
        return None
    if "\\" in url:
        return None
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not host:
        return None
    if "@" in parts.netloc:
        return None
    return url


def state_json(place: Jurisdiction | None) -> dict[str, Any] | None:
    if place is None:
        return None
    return {"code": place.code, "name": place.name, "covered": place.covered}


def citation_json(cited: CitedAuthority) -> dict[str, Any]:
    return {
        "citation": cited.citation,
        "case_name": cited.case_name,
        "kind": cited.kind,
        "as_of_date": cited.as_of_date.isoformat(),
        "source_url": safe_link(cited.source_url),
    }


def answer_json(answer: Answer) -> dict[str, Any]:
    return {
        "kind": answer.kind,
        "declined": answer.declined,
        "decline_reason": answer.decline_reason,
        "as_of_dates": [day.isoformat() for day in answer.as_of_dates],
        "citations": [citation_json(cited) for cited in answer.citations],
    }


def reply_type(reply: Reply) -> ReplyType:
    if reply.answer is not None:
        return "decline" if reply.answer.declined else "answer"
    return "intake" if reply.asked_intake else "notice"


def chat_response(reply: Reply, saved: ConversationState) -> dict[str, Any]:
    """The response body for one turn. `Reply.error` is never included."""
    return {
        "reply": {
            "type": reply_type(reply),
            "text": reply.text,
            "answer": answer_json(reply.answer) if reply.answer is not None else None,
        },
        "state": state_json(saved.state),
        "pending_situation": saved.pending_situation,
        "intake_pending": saved.pending_situation is not None,
    }


def notice_response(text: str) -> dict[str, Any]:
    """A fixed notice from the web layer, for a client that has no state yet."""
    return {
        "reply": {"type": "notice", "text": text, "answer": None},
        "state": None,
        "pending_situation": None,
        "intake_pending": False,
    }
