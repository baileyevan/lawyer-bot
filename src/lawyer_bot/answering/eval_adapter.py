"""The answer function for `evaluation run --answers` (brief R26)."""

from lawyer_bot.answering.answerer import Answerer
from lawyer_bot.answering.conversation import Conversation
from lawyer_bot.evaluation.answers import AnswerFn, EvalAnswer

SKIP_COMMAND = "/skip"


def make_answer_fn(answerer: Answerer) -> AnswerFn:
    """An `AnswerFn` that asks each question in a fresh Conversation for its state.

    When the bot asks Intake, it sends `/skip` and scores the Issue Assessment that
    follows, with `asked_intake=True`. A failed turn re-raises its exception, so the
    evaluation records it as an answer error instead of a decline.
    """

    def answer_fn(question: str, state: str) -> EvalAnswer:
        conversation = Conversation(answerer)
        conversation.send(f"/state {state}")
        if conversation.state is None:
            raise ValueError("the question's state is not a U.S. state")
        reply = conversation.send(question)
        asked_intake = reply.asked_intake
        if asked_intake:
            reply = conversation.send(SKIP_COMMAND)
        if reply.error is not None:
            raise reply.error
        answer = reply.answer
        return EvalAnswer(
            text=reply.text,
            cited_citations=[c.citation for c in answer.citations] if answer else [],
            declined=answer.declined if answer else False,
            asked_intake=asked_intake,
        )

    return answer_fn
