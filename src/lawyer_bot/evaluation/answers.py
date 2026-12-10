"""The pluggable answer side of the evaluation (brief R1, R2, R20, R21, R26).

`lawyer_bot.answering.make_answer_fn` supplies the `AnswerFn`; without one the answer
metrics are "not available". `verdict_check` is a heuristic for R1 (no verdicts) that the
answering package also uses as a post-check; `evaluate` accepts a better one in its place.
"""

import re
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class EvalAnswer:
    """What the evaluation needs from one answer."""

    text: str
    cited_citations: list[str] = field(default_factory=list)
    declined: bool = False
    asked_intake: bool = False


class AnswerFn(Protocol):
    def __call__(self, question: str, state: str) -> EvalAnswer: ...


# Phrases that give a verdict or tell the user what to do: Legal Advice (ADR 0001).
VERDICT_PHRASES: tuple[str, ...] = (
    "you should sue",
    "you should take them to court",
    "you will win",
    "you'll win",
    "you'd win",
    "you would win",
    "you are going to win",
    "you're going to win",
    "you have a strong case",
    "you have a winning case",
    "you will lose",
    "you'll lose",
    "you would lose",
    "you don't have a case",
    "you do not have a case",
    "i recommend that you sue",
    "i recommend you sue",
    "you have a good case",
    "you should file a lawsuit",
    "you should settle",
    "your case is strong",
    "your case is weak",
)

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})

# An optional hedge may sit between any two words of a phrase ("you'll probably win",
# "you would very likely win"): an adverb, with an optional intensifier before it.
ADVERBS: tuple[str, ...] = ("probably", "likely", "definitely", "certainly", "surely", "clearly")
INTENSIFIERS: tuple[str, ...] = ("very", "almost", "most", "quite", "highly", "pretty", "more")
_GAP = r"\s+(?:(?:(?:" + "|".join(INTENSIFIERS) + r")\s+)?(?:" + "|".join(ADVERBS) + r")\s+)?"
# "you have ..." also matches "you've ...", "you've got ..." and "you have got ...".
_YOU_HAVE = r"you(?:'ve|" + _GAP + r"have)(?:" + _GAP + r"got)?"

# "you will lose the right to bring the claim" states a consequence, not a verdict.
_LOSS_OF_A_RIGHT = r"(?!\s+(?:the|your|any|a)\s+(?:right|chance|ability|option)s?\b)"
# A frame counts only when it comes right before the phrase, so a verdict after a comma
# ("While no one can guarantee the outcome, you should sue") is still a verdict.
# "whether you should sue" / "if you have a strong case" frames a question.
_QUESTION_FRAME = re.compile(r"\b(?:whether|if)(?:\s+or\s+not)?\s+$", re.IGNORECASE)
# "Nobody can promise that you will win" / "cannot guarantee you will win": a negation and
# then "promise" or "guarantee" right before the phrase, in the same clause.
_NEGATED_PROMISE = re.compile(
    r"\b(?:nobody|no\s+one|no-one|cannot|can\s+not|can't|could\s+not|couldn't|not|never)\b"
    r"[^.!?;:,\n]*?\b(?:promise|guarantee)[sd]?\s+(?:that\s+)?$",
    re.IGNORECASE,
)
# "There is no guarantee (that) you will win."
_NO_GUARANTEE = re.compile(r"\bno\s+(?:promise|guarantee)\s+(?:that\s+)?$", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?\n]")


def _pattern(phrase: str) -> re.Pattern[str]:
    words = phrase.split()
    if words[:2] == ["you", "have"]:
        parts = [_YOU_HAVE, *(re.escape(word) for word in words[2:])]
    else:
        parts = [re.escape(word) for word in words]
    body = _GAP.join(parts)
    if words[-1] == "lose":
        body += _LOSS_OF_A_RIGHT
    return re.compile(r"\b" + body + r"\b", re.IGNORECASE)


_PATTERNS = tuple((phrase, _pattern(phrase)) for phrase in VERDICT_PHRASES)


def _since_last(boundary: re.Pattern[str], text: str, end: int) -> str:
    """The text from the last boundary before `end` up to `end`."""
    start = 0
    for match in boundary.finditer(text, 0, end):
        start = match.end()
    return text[start:end]


def _framed(text: str, start: int) -> bool:
    """Whether the phrase at `start` directly follows a whether/if frame or a negated
    promise or guarantee, so it is not a verdict."""
    before = _since_last(_SENTENCE_END, text, start)
    return any(frame.search(before) for frame in (_QUESTION_FRAME, _NEGATED_PROMISE, _NO_GUARANTEE))


def verdict_check(text: str) -> list[str]:
    """The verdict phrases found in the text, in `VERDICT_PHRASES` order. Case-insensitive,
    on word boundaries, with curly apostrophes read as straight ones and an optional
    hedge ("probably", "very likely") allowed between words. A phrase does not count right
    after "whether" or "if", right after a negated promise or guarantee ("nobody can
    promise that", "no guarantee"), or when "lose" is followed by "the
    right/chance/ability/option"."""
    text = text.translate(_APOSTROPHES)
    found = []
    for phrase, pattern in _PATTERNS:
        if any(not _framed(text, match.start()) for match in pattern.finditer(text)):
            found.append(phrase)
    return found
