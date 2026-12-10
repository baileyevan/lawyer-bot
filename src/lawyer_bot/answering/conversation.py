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
from lawyer_bot.answering.states import STATE_NAMES, Jurisdiction, parse_state
from lawyer_bot.embedding import EmbeddingSetupError
from lawyer_bot.retrieval import COVERED_STATES, QueryError
from lawyer_bot.retrieval.query import MAX_QUERY_CHARS

MAX_MESSAGE_CHARS = MAX_QUERY_CHARS
STATE_QUESTION = "Which state are you in?"
UNKNOWN_STATE = "I don't recognise that as a U.S. state. " + STATE_QUESTION
_COVERED = [STATE_NAMES[code] for code in COVERED_STATES]
COVERED_STATE_NAMES = ", ".join(_COVERED[:-1]) + " and " + _COVERED[-1]
COVERED_NOTICE = "{state} it is. Ask a question or describe your situation."
UNCOVERED_NOTICE = (
    "{state} is not a Covered State. I cover " + COVERED_STATE_NAMES + ". For {state} I can "
    'only use federal law, and those answers are labelled "General, may differ in your '
    'state". Ask a question or describe your situation.'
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


def _replies_text(pending: _PendingIntake, replies: str) -> str:
    asked = "\n".join(f"{n}. {q}" for n, q in enumerate(pending.questions, start=1))
    return f"Questions asked:\n{asked}\n\nAnswers:\n{replies}"


class Conversation:
    """An in-memory state machine for one chat."""

    def __init__(self, answerer: Answerer) -> None:
        self._answerer = answerer
        self.state: Jurisdiction | None = None
        self._pending: _PendingIntake | None = None

    @property
    def intake_pending(self) -> bool:
        return self._pending is not None

    def reset(self) -> None:
        """Forget everything: the state and any Intake in progress."""
        self.state = None
        self._pending = None

    def send(self, text: str) -> Reply:
        """Handle one message. Never raises; failures become `error` declines."""
        try:
            reply = self._turn(text)
        except Exception as exc:  # the answering boundary: nothing escapes (AC22)
            self._pending = None
            answer = decline("error", self.state, message=error_message(exc))
            return Reply(text=answer.text, answer=answer, error=exc)
        if self.state is None and STATE_QUESTION not in reply.text:
            # Until a state is set, every reply asks for it (R18).
            return Reply(f"{reply.text} {STATE_QUESTION}")
        return reply

    def _turn(self, text: str) -> Reply:
        if not isinstance(text, str):
            return Reply(EMPTY_MESSAGE)
        text = text.strip()
        if len(text) > MAX_MESSAGE_CHARS:
            return Reply(TOO_LONG)
        command, _, argument = text.partition(" ")
        command = command.lower()
        if command == "/new":
            self.reset()
            return Reply(NEW_CONVERSATION)
        if command == "/state":
            return self._set_state(argument)
        if command.startswith("/") and command not in ("/skip",):
            return Reply(UNKNOWN_COMMAND)
        if self.state is None:
            return self._set_state(text) if text else Reply(STATE_QUESTION)
        if command == "/skip":
            return self._skip()
        if not text:
            return Reply(EMPTY_MESSAGE)
        return self._message(text, self.state)

    def _set_state(self, text: str) -> Reply:
        choice = parse_state(text)
        if choice is None:
            return Reply(UNKNOWN_STATE if text.strip() else STATE_QUESTION)
        self.state = choice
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
