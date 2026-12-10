"""The pluggable answer side of the evaluation (brief R1, R2, R20, R21, R26).

Milestone 6 supplies an `AnswerFn`. Until then the answer metrics are "not available".
`verdict_check` is a first heuristic for R1 (no verdicts); `evaluate` accepts a better
one in its place.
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
)

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})


def _pattern(phrase: str) -> re.Pattern[str]:
    words = [re.escape(word) for word in phrase.split()]
    return re.compile(r"\b" + r"\s+".join(words) + r"\b", re.IGNORECASE)


_PATTERNS = tuple((phrase, _pattern(phrase)) for phrase in VERDICT_PHRASES)


def verdict_check(text: str) -> list[str]:
    """The verdict phrases found in the text, in `VERDICT_PHRASES` order. Case-insensitive,
    on word boundaries, with curly apostrophes read as straight ones."""
    text = text.translate(_APOSTROPHES)
    return [phrase for phrase, pattern in _PATTERNS if pattern.search(text)]
