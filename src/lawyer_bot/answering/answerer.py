"""Answer generation with cite-or-decline (brief R1, R2, R3, R19, ADR 0001).

`Answerer` retrieves pieces, asks the model for JSON that points at them, keeps only the
statements that cite retrieved pieces and hold no verdict, and renders the answer in
code. Anything short of that is a decline with a Referral.
"""

from collections.abc import Callable, Sequence

from lawyer_bot.answering import prompts, render
from lawyer_bot.answering.answer_types import (
    Answer,
    AnswerKind,
    CitedAuthority,
    DeclineReason,
)
from lawyer_bot.answering.llm import ChatMessage, ChatProvider
from lawyer_bot.answering.route import route
from lawyer_bot.answering.states import Jurisdiction
from lawyer_bot.answering.validate import (
    ASSESSMENT_LISTS,
    DIRECT_LISTS,
    CheckedReply,
    ParsedReply,
    check_points,
    parse_reply,
)
from lawyer_bot.evaluation.answers import verdict_check
from lawyer_bot.retrieval import QueryError, SearchResult
from lawyer_bot.retrieval.query import MAX_QUERY_CHARS, check_characters

SearchFn = Callable[[str, str | None, int], list[SearchResult]]

DEFAULT_ANSWER_K = 8
# Intake replies arrive with the follow-up questions they answer, so they may be longer.
MAX_REPLIES_CHARS = 2 * MAX_QUERY_CHARS
DIRECT_MAX_TOKENS = 1_024
ASSESSMENT_MAX_TOKENS = 1_536

PRACTICE_AREAS_TEXT = (
    "car accidents and other injuries, landlord and tenant problems, debt collection and "
    "consumer problems, and employment"
)
OUT_OF_SCOPE_TEXT = (
    "This is about {topic}, which is outside what I cover. I give Legal Information only "
    f"about {PRACTICE_AREAS_TEXT}."
)
NO_AUTHORITIES_TEXT = (
    "I don't have Authorities that answer this, so I can't give you Legal Information on it."
)
UNCOVERED_TEXT = (
    "{state} is not a Covered State, so I can only use federal Authorities, and I found "
    "none that answer this."
)
ERROR_TEXTS: dict[str, str] = {
    "llm": "The answering model is not reachable right now. Please try again in a few minutes.",
    "search": "The search failed.",
    "query": "That message can't be searched (too long or contains unsupported characters).",
    "embedding": "The search model is not set up.",
    "other": "Something went wrong while answering.",
}


def decline(
    reason: DeclineReason,
    place: Jurisdiction | None,
    kind: AnswerKind = "direct",
    *,
    message: str | None = None,
    dropped_points: int = 0,
) -> Answer:
    """A declined answer: a plain message, the Referral and the disclaimer."""
    if message is None:
        message = NO_AUTHORITIES_TEXT
        if place is not None and not place.covered:
            message = UNCOVERED_TEXT.format(state=place.name)
    return Answer(
        text=render.render_decline(message, place),
        kind=kind,
        declined=True,
        decline_reason=reason,
        dropped_points=dropped_points,
    )


def _relevant(results: Sequence[SearchResult]) -> bool:
    """At least one piece shares words with the query or was cited in it (AC13c)."""
    return any(r.citation_match or r.keyword_rank is not None for r in results)


class Answerer:
    """The single entry point for answers: direct answers and Issue Assessments."""

    def __init__(self, search_fn: SearchFn, provider: ChatProvider, *, k: int = DEFAULT_ANSWER_K):
        self._search = search_fn
        self._provider = provider
        self.k = k

    def answer(self, question: str, jurisdiction: Jurisdiction) -> Answer:
        """A direct answer to a question about what the law says (R21)."""
        return self._run("direct", question, None, jurisdiction)

    def assess(
        self, situation: str, intake_replies: str | None, jurisdiction: Jurisdiction
    ) -> Answer:
        """An Issue Assessment of the user's situation, with their Intake replies (R20)."""
        return self._run("issue_assessment", situation, intake_replies, jurisdiction)

    def _run(
        self,
        kind: AnswerKind,
        text: str,
        replies: str | None,
        place: Jurisdiction,
    ) -> Answer:
        if not isinstance(text, str) or len(text) > MAX_QUERY_CHARS:
            raise QueryError(f"the message is longer than {MAX_QUERY_CHARS:,} characters")
        if replies is not None and len(replies) > MAX_REPLIES_CHARS:
            raise QueryError(f"the replies are longer than {MAX_REPLIES_CHARS:,} characters")
        routed = route(text)
        if routed.kind == "out_of_scope":
            topic = routed.out_of_scope_reason or "a topic"
            return decline(
                "out_of_scope", place, kind, message=OUT_OF_SCOPE_TEXT.format(topic=topic)
            )
        if replies:
            check_characters(replies)
        state = place.code if place.covered else None
        results = list(self._search(text, state, self.k))
        if not results:
            return decline("no_results", place, kind)
        if not _relevant(results):
            return decline("not_relevant", place, kind)

        if kind == "direct":
            system = prompts.DIRECT_SYSTEM_PROMPT
            user = prompts.direct_user_message(text, results, place)
            list_names, max_tokens = DIRECT_LISTS, DIRECT_MAX_TOKENS
        else:
            system = prompts.ASSESSMENT_SYSTEM_PROMPT
            user = prompts.assessment_user_message(text, replies, results, place)
            list_names, max_tokens = ASSESSMENT_LISTS, ASSESSMENT_MAX_TOKENS

        parsed = self._ask(system, user, list_names, max_tokens)
        if parsed is None:
            return decline("unparseable", place, kind)
        if parsed.insufficient:
            return decline("insufficient", place, kind)
        checked = check_points(parsed, results)
        if checked.total == 0:
            return decline("no_valid_points", place, kind, dropped_points=checked.dropped)
        return self._render(kind, checked, results, place)

    def _ask(
        self, system: str, user: str, list_names: Sequence[str], max_tokens: int
    ) -> ParsedReply | None:
        """The parsed reply, asking once more with a correction if the first is not JSON
        of the right shape."""
        messages = [ChatMessage("user", user)]
        reply = self._provider.complete(system, messages, max_tokens=max_tokens)
        parsed = parse_reply(reply, list_names)
        if parsed is not None:
            return parsed
        messages += [
            ChatMessage("assistant", reply),
            ChatMessage("user", prompts.CORRECTION_MESSAGE),
        ]
        reply = self._provider.complete(system, messages, max_tokens=max_tokens)
        return parse_reply(reply, list_names)

    def _render(
        self,
        kind: AnswerKind,
        checked: CheckedReply,
        results: Sequence[SearchResult],
        place: Jurisdiction,
    ) -> Answer:
        points = [point for name in checked.lists for point in checked.lists[name]]
        cited: tuple[CitedAuthority, ...] = render.cited_authorities(points, results)
        if kind == "direct":
            text = render.render_direct(checked.lists["points"], results, place, cited)
        else:
            text = render.render_assessment(checked.lists, results, place, cited)
        if verdict_check(text):  # the last guard: valid templates never hit
            return decline("verdict", place, kind, dropped_points=checked.dropped)
        return Answer(
            text=text,
            kind=kind,
            citations=cited,
            dropped_points=checked.dropped,
        )
