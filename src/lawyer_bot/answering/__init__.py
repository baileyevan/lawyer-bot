"""Answer generation (brief R1-R3, R18-R21): Legal Information only, cite or decline.

`Conversation(Answerer(search_fn, provider))` holds one chat in memory. `send(text)`
asks for the state, routes each message to a direct answer, Intake or a decline, and
returns a `Reply` whose `Answer` cites only retrieved Authorities, shows the As-of Date
and ends with a Referral. Importing this package loads no model.
"""

from lawyer_bot.answering.answer_types import Answer, CitedAuthority, DeclineReason
from lawyer_bot.answering.answerer import Answerer, SearchFn
from lawyer_bot.answering.conversation import Conversation, Reply
from lawyer_bot.answering.eval_adapter import make_answer_fn
from lawyer_bot.answering.llm import (
    AnthropicProvider,
    ChatMessage,
    ChatProvider,
    LlmError,
    OllamaProvider,
    get_provider,
)
from lawyer_bot.answering.route import Route, route
from lawyer_bot.answering.states import Jurisdiction, StateChoice, jurisdiction, parse_state

__all__ = [
    "Answer",
    "Answerer",
    "AnthropicProvider",
    "ChatMessage",
    "ChatProvider",
    "CitedAuthority",
    "Conversation",
    "DeclineReason",
    "Jurisdiction",
    "LlmError",
    "OllamaProvider",
    "Reply",
    "Route",
    "SearchFn",
    "StateChoice",
    "get_provider",
    "jurisdiction",
    "make_answer_fn",
    "parse_state",
    "route",
]
