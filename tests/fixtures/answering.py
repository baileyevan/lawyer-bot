"""Fakes for answering tests: a scripted provider, a fake search and result builders."""

import json
from datetime import date

from lawyer_bot.answering import Answerer, jurisdiction
from lawyer_bot.retrieval import SearchResult

AS_OF = date(2022, 11, 1)
DEPOSIT = "O.C.G.A. § 44-7-34"
DEPOSIT_URL = "https://archive.org/details/gov.ga.ocga.2022/44-7-34"
REMEDIES = "O.C.G.A. § 44-7-35"
REMEDIES_URL = "https://archive.org/details/gov.ga.ocga.2022/44-7-35"
GA = jurisdiction("GA")
DEPOSIT_TEXT = (
    "Within one month after the tenancy ends, the landlord shall return the full security "
    "deposit to the tenant. The landlord may keep part of the deposit to cover damage beyond "
    "normal wear and tear and must give the tenant a written list of damages."
)
REMEDIES_TEXT = (
    "A landlord who fails to return the security deposit or to give the list of damages is "
    "liable to the tenant for three times the sum improperly withheld."
)
# Statements the fake sources support (grounding checks pass).
DEPOSIT_POINT = "The landlord must return the security deposit within one month."
REMEDIES_POINT = "A landlord who improperly withholds the deposit is liable to the tenant."
SHARED_POINT = "The landlord must return the security deposit to the tenant."
OHIO = jurisdiction("OH")


def result(
    authority_id: int = 1,
    citation: str = DEPOSIT,
    *,
    source_url: str | None = None,
    as_of_date: date = AS_OF,
    keyword_rank: int | None = 1,
    citation_match: bool = False,
    text: str = DEPOSIT_TEXT,
    **extra,
) -> SearchResult:
    values = dict(
        piece_id=authority_id * 10,
        authority_id=authority_id,
        position=0,
        text=text,
        kind="statute",
        jurisdiction="GA",
        citation=citation,
        title="Return of security deposit",
        source_url=source_url or f"https://example.test/{authority_id}",
        as_of_date=as_of_date,
        case_name=None,
        court=None,
        court_level=None,
        year=None,
        score=0.5,
        keyword_rank=keyword_rank,
        vector_rank=1,
        citation_match=citation_match,
    )
    values.update(extra)
    return SearchResult(**values)


def deposit_results() -> list[SearchResult]:
    return [
        result(1, DEPOSIT, source_url=DEPOSIT_URL),
        result(
            2, REMEDIES, source_url=REMEDIES_URL, as_of_date=date(2023, 2, 1), text=REMEDIES_TEXT
        ),
    ]


def point(text: str, *sources: str) -> dict:
    return {"text": text, "sources": list(sources)}


def direct_reply(*points: dict, insufficient: bool = False) -> str:
    return json.dumps({"insufficient": insufficient, "points": list(points)})


def assessment_reply(
    elements=(), deadlines=(), strengthens=(), weakens=(), insufficient=False
) -> str:
    return json.dumps(
        {
            "insufficient": insufficient,
            "elements": list(elements),
            "deadlines": list(deadlines),
            "strengthens": list(strengthens),
            "weakens": list(weakens),
        }
    )


GOOD_DIRECT = direct_reply(point("The landlord must return the deposit within one month.", "S1"))


class FakeProvider:
    """Returns scripted replies in order (the last one repeats) and records every call.
    A reply that is an exception is raised instead."""

    def __init__(self, *replies):
        self.replies = list(replies) or [GOOD_DIRECT]
        self.calls: list[dict] = []

    def complete(self, system, messages, *, max_tokens):
        self.calls.append({"system": system, "messages": list(messages), "max_tokens": max_tokens})
        index = min(len(self.calls) - 1, len(self.replies) - 1)
        reply = self.replies[index]
        if isinstance(reply, BaseException):
            raise reply
        return reply


class FakeSearchFn:
    """Returns fixed results (or raises) and records every call."""

    def __init__(self, results=None, error: BaseException | None = None):
        self.results = deposit_results() if results is None else list(results)
        self.error = error
        self.calls: list[tuple[str, str | None, int]] = []

    def __call__(self, query, state, k):
        self.calls.append((query, state, k))
        if self.error is not None:
            raise self.error
        return list(self.results)


def make_answerer(*replies, results=None, error=None, k=8):
    search = FakeSearchFn(results, error)
    provider = FakeProvider(*replies)
    return Answerer(search, provider, k=k), search, provider
