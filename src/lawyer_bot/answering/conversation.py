"""One conversation, in memory only (brief R5, R18-R21).

`Conversation.send(text)` handles one turn and never raises. It asks for the state first,
routes each message to a direct answer, Intake or a decline, and turns every failure into
a decline with a fixed message. History lives only in this object; `/new` clears it.
"""

from dataclasses import dataclass, field

import psycopg

from lawyer_bot.answering.answer_types import Answer
from lawyer_bot.answering.answerer import ERROR_TEXTS, Answerer, decline
from lawyer_bot.answering.intake import intake_questions, intake_text
from lawyer_bot.answering.llm import LlmError
from lawyer_bot.answering.route import route
from lawyer_bot.answering.states import (
    STATE_NAMES,
    Jurisdiction,
    jurisdiction,
    near_state,
    parse_state,
    word_code_state,
)
from lawyer_bot.embedding import EmbeddingSetupError
from lawyer_bot.retrieval import COVERED_STATES, QueryError
from lawyer_bot.retrieval.query import MAX_QUERY_CHARS, check_characters

MAX_MESSAGE_CHARS = MAX_QUERY_CHARS
STATE_QUESTION = "Which state are you in?"
NOT_A_STATE = "I don't recognize that as a U.S. state."
UNKNOWN_STATE = NOT_A_STATE + " " + STATE_QUESTION
# Before a state is set, free text that is not a state (a greeting, a question) gets this.
STATE_FIRST = "I need to know your state before I can help. " + STATE_QUESTION
# Added to STATE_FIRST when the text looks like a question (`_looks_like_question`). The
# question is not kept, so the user is told to ask it again.
ASK_AGAIN = "If you asked a question, please ask it again after that."
# "/state ok": a code that is also a common word, typed in lower or title case.
WORD_CODE_HINT = "Did you mean {state}? If so, type {state} or {code} (in capitals)."
# A bare "ok" before a state is set: added to STATE_FIRST; the state is not set.
WORD_CODE_ASIDE = "If you meant {state}, type {state} or {code} (in capitals)."
# A near miss of a state name ("Gorgia", `near_state`): added to STATE_FIRST or
# NOT_A_STATE ("/state Gorgia"). Only a hint: the state is never set from a guess.
NEAR_STATE_HINT = "Did you mean {state}? If so, type {state} or {code}."
# A "yes" right after either hint: the state is still not set from the guess.
CONFIRM_HINT = "Please type {state} or {code} to confirm."
# The same three with a state already set: bare text then goes to the answerer, not to
# `_set_state`, so the next step must be a `/state` command. The web chat also uses these
# before a state is set, because it accepts only commands until then.
WORD_CODE_HINT_COMMAND = (
    "Did you mean {state}? If so, type /state {state} or /state {code} (in capitals)."
)
NEAR_STATE_HINT_COMMAND = "Did you mean {state}? If so, type /state {state} or /state {code}."
CONFIRM_HINT_COMMAND = "Please type /state {state} or /state {code} to confirm."
# A failed "/state <x>" when a state is already set.
STATE_UNCHANGED = "Your state is still {state}."
# A bare "/state" when a state is already set.
STATE_CURRENT = "Your state is still {state}. To change it, type /state and the state name or code."
_AFFIRMATIVES = frozenset({"yes", "yeah", "yep", "y"})
_COVERED = [STATE_NAMES[code] for code in COVERED_STATES]
COVERED_STATE_NAMES = ", ".join(_COVERED[:-1]) + " and " + _COVERED[-1]
COVERED_NOTICE = "{state} it is. Ask a question or describe your situation."
UNCOVERED_NOTICE = (
    "{state} is not a Covered State. I cover " + COVERED_STATE_NAMES + ". For {state} I can "
    "only use federal law, and no federal law is loaded yet, so most questions will be "
    "declined with a pointer to legal help. Any answer I can give is labelled "
    '"General, may differ in your state". Ask a question or describe your situation.'
)
NEW_CONVERSATION = "Started a new conversation. " + STATE_QUESTION
NOTHING_TO_SKIP = (
    "There are no follow-up questions to skip. Ask a question or describe your situation."
)
EMPTY_MESSAGE = "Please type a question or describe your situation."
TOO_LONG = f"That message is longer than {MAX_MESSAGE_CHARS:,} characters. Please shorten it."
COMMANDS_TEXT = (
    "Commands: /state <name or code> changes the state, /skip skips the follow-up "
    "questions, /new starts over, /quit ends the chat."
)
UNKNOWN_COMMAND = "I don't know that command. " + COMMANDS_TEXT


@dataclass(frozen=True)
class Reply:
    """What the bot says for one turn. `answer` is set when an answer or decline was
    given. `error` holds the exception behind an `error` decline, for callers that need
    its type (the evaluation); it is never part of `text`."""

    text: str
    answer: Answer | None = None
    asked_intake: bool = False
    error: Exception | None = field(default=None, repr=False, compare=False)

    @property
    def declined(self) -> bool:
        return self.answer is not None and self.answer.declined


@dataclass(frozen=True)
class _PendingIntake:
    situation: str
    questions: tuple[str, ...]


@dataclass(frozen=True)
class ConversationState:
    """What a stateless caller (the web page) keeps between turns: the chosen state and
    the situation whose Intake is pending. Nothing else: the Intake questions are rebuilt
    from the situation, and answers, citations and links are never part of it."""

    state: Jurisdiction | None = None
    pending_situation: str | None = None


def _pending_from(situation: object) -> _PendingIntake | None:
    """The Intake for a pending situation from outside, or None when the text is not one
    this conversation would have asked Intake for (too long, unsupported characters, or
    not routed as a situation)."""
    if not isinstance(situation, str):
        return None
    text = situation.strip()
    if not text or len(text) > MAX_MESSAGE_CHARS:
        return None
    try:
        check_characters(text)
    except QueryError:
        return None
    routed = route(text)
    if routed.kind != "situation":
        return None
    return _PendingIntake(situation=text, questions=intake_questions(routed.practice_area))


def error_message(exc: BaseException) -> str:
    """A fixed one-line message for each class of failure. Never the exception text."""
    if isinstance(exc, LlmError):
        return ERROR_TEXTS["llm"]
    if isinstance(exc, QueryError):
        return ERROR_TEXTS["query"]
    if isinstance(exc, EmbeddingSetupError):
        return ERROR_TEXTS["embedding"]
    if isinstance(exc, psycopg.Error):
        return ERROR_TEXTS["search"]
    return ERROR_TEXTS["other"]


def _looks_like_question(text: str) -> bool:
    """Whether free text is long enough to be a question worth asking again: 3 or more
    words, or a "?". Bare words and short greetings ("hi", "hello there") are not."""
    return "?" in text or len(text.split()) >= 3


def _is_affirmative(text: str) -> bool:
    """Whether a message is a bare "yes" ("yes", "yeah", "yep", "y"; any case, trailing
    "." or "!" ignored). Longer replies ("yes please") are not."""
    return text.strip().rstrip(".!").strip().casefold() in _AFFIRMATIVES


def _replies_text(pending: _PendingIntake, replies: str) -> str:
    asked = "\n".join(f"{n}. {q}" for n, q in enumerate(pending.questions, start=1))
    return f"Questions asked:\n{asked}\n\nAnswers:\n{replies}"


class Conversation:
    """An in-memory state machine for one chat."""

    def __init__(self, answerer: Answerer, *, state_by_command: bool = False) -> None:
        self._answerer = answerer
        # True when the caller accepts a state only as a `/state` command (the web chat):
        # hints then name the command even before a state is set. Set by server code only.
        self._state_by_command = state_by_command
        self.state: Jurisdiction | None = None
        self._pending: _PendingIntake | None = None
        # The state named by a "Did you mean ...?" hint in the last reply, for one turn
        # only. A state code from the fixed table, never chat text, and never exported.
        self._hinted: Jurisdiction | None = None

    @classmethod
    def from_state(
        cls, answerer: Answerer, saved: ConversationState, *, state_by_command: bool = False
    ) -> "Conversation":
        """A conversation that continues from `saved`. The saved state is untrusted: the
        Jurisdiction is rebuilt from its code, and a pending situation that fails the
        checks in `_pending_from` is dropped (no Intake pending)."""
        conversation = cls(answerer, state_by_command=state_by_command)
        place = saved.state
        if place is not None and place.code in STATE_NAMES:
            conversation.state = jurisdiction(place.code)
            conversation._pending = _pending_from(saved.pending_situation)
        return conversation

    def export_state(self) -> ConversationState:
        """The state a caller keeps to continue this conversation with `from_state`."""
        pending = self._pending.situation if self._pending is not None else None
        return ConversationState(state=self.state, pending_situation=pending)

    @property
    def _by_command(self) -> bool:
        """Whether hints must name the `/state` command (a state is set, or the caller
        accepts a state only as a command)."""
        return self.state is not None or self._state_by_command

    @property
    def intake_pending(self) -> bool:
        return self._pending is not None

    def reset(self) -> None:
        """Forget everything: the state, any Intake in progress and any pending hint."""
        self.state = None
        self._pending = None
        self._hinted = None

    def send(self, text: str) -> Reply:
        """Handle one message. Never raises; failures become `error` declines."""
        pending_before = self._pending
        try:
            reply = self._turn(text)
        except Exception as exc:  # the answering boundary: nothing escapes (AC22)
            # Keep any Intake that was pending, so the user can send the replies again
            # once the failure (e.g. an unreachable model) has passed.
            self._pending = pending_before
            answer = decline("error", self.state, message=error_message(exc))
            return Reply(text=answer.text, answer=answer, error=exc)
        if self.state is None and STATE_QUESTION not in reply.text:
            # Until a state is set, every reply asks for it (R18).
            return Reply(f"{reply.text} {STATE_QUESTION}")
        return reply

    def _turn(self, text: str) -> Reply:
        hinted, self._hinted = self._hinted, None  # a hint lasts for one message only
        if not isinstance(text, str):
            return Reply(EMPTY_MESSAGE)
        text = text.strip()
        if len(text) > MAX_MESSAGE_CHARS:
            return Reply(TOO_LONG)
        if hinted is not None and _is_affirmative(text):
            # Never set the state from a guess: ask the user to type it.
            confirm = CONFIRM_HINT_COMMAND if self._by_command else CONFIRM_HINT
            return Reply(confirm.format(state=hinted.name, code=hinted.code))
        command, _, argument = text.partition(" ")
        command = command.lower()
        if command == "/new":
            self.reset()
            return Reply(NEW_CONVERSATION)
        if command == "/state":
            return self._set_state(argument, explicit=True)
        if command.startswith("/") and command not in ("/skip",):
            return Reply(UNKNOWN_COMMAND)
        if self.state is None:
            return self._set_state(text) if text else Reply(STATE_QUESTION)
        if command == "/skip":
            return self._skip()
        if not text:
            return Reply(EMPTY_MESSAGE)
        return self._message(text, self.state)

    def _set_state(self, text: str, *, explicit: bool = False) -> Reply:
        """Set the state from `text`. `explicit` is True for `/state <x>`: only then is a
        refusal worded as a failed state choice (ending with `STATE_UNCHANGED` when a state
        is already set); free text gets `STATE_FIRST`. A word code or a near miss only adds
        a hint, remembered for one turn so a "yes" gets `CONFIRM_HINT`: the state is never
        set from a guess. With a state set (or `state_by_command`), the hints name the
        `/state` command instead. A bare "/state" with a state set gets `STATE_CURRENT`."""
        choice = parse_state(text)
        if choice is None:
            if not text.strip():
                if explicit and self.state is not None:
                    return Reply(STATE_CURRENT.format(state=self.state.name))
                return Reply(STATE_QUESTION)
            unchanged = (
                STATE_UNCHANGED.format(state=self.state.name)
                if explicit and self.state is not None
                else None
            )
            meant = word_code_state(text)
            if meant is not None:
                if explicit:
                    self._hinted = meant
                    word_hint = WORD_CODE_HINT_COMMAND if self._by_command else WORD_CODE_HINT
                    hint = word_hint.format(state=meant.name, code=meant.code)
                    return Reply(f"{hint} {unchanged}" if unchanged else hint)
                aside = WORD_CODE_ASIDE.format(state=meant.name, code=meant.code)
                return Reply(f"{STATE_FIRST} {aside}")
            near = near_state(text)
            self._hinted = near
            near_hint = NEAR_STATE_HINT_COMMAND if self._by_command else NEAR_STATE_HINT
            hint = near_hint.format(state=near.name, code=near.code) if near else None
            if explicit:
                refusal = f"{NOT_A_STATE} {hint}" if hint else NOT_A_STATE
                if unchanged:
                    return Reply(f"{refusal} {unchanged}")
                return Reply(refusal if hint else UNKNOWN_STATE)
            if hint:
                return Reply(f"{hint} {STATE_FIRST}")
            return Reply(
                f"{STATE_FIRST} {ASK_AGAIN}" if _looks_like_question(text) else STATE_FIRST
            )
        self.state = choice
        self._hinted = None
        self._pending = None  # changing the state cancels Intake (R18)
        notice = COVERED_NOTICE if choice.covered else UNCOVERED_NOTICE
        return Reply(notice.format(state=choice.name))

    def _skip(self) -> Reply:
        pending, self._pending = self._pending, None
        if pending is None or self.state is None:
            return Reply(NOTHING_TO_SKIP)
        return self._answered(self._answerer.assess(pending.situation, None, self.state))

    def _message(self, text: str, place: Jurisdiction) -> Reply:
        routed = route(text)
        if routed.kind == "out_of_scope":
            self._pending = None
            return self._answered(self._answerer.answer(text, place))
        if self._pending is not None:
            pending, self._pending = self._pending, None
            replies = _replies_text(pending, text)
            return self._answered(self._answerer.assess(pending.situation, replies, place))
        if routed.kind == "situation":
            questions = intake_questions(routed.practice_area)
            self._pending = _PendingIntake(situation=text, questions=questions)
            return Reply(intake_text(questions), asked_intake=True)
        if routed.wants_assessment:
            return self._answered(self._answerer.assess(text, None, place))
        return self._answered(self._answerer.answer(text, place))

    @staticmethod
    def _answered(answer: Answer) -> Reply:
        return Reply(text=answer.text, answer=answer)
