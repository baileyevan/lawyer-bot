"""The answer the bot gives, as data: what `Answerer` returns and a UI renders."""

from dataclasses import dataclass
from datetime import date
from typing import Literal

DeclineReason = Literal[
    "out_of_scope",
    "no_results",
    "not_relevant",
    "insufficient",
    "no_valid_points",
    "unparseable",
    "verdict",
    "error",
]
AnswerKind = Literal["direct", "issue_assessment"]


@dataclass(frozen=True)
class CitedAuthority:
    """An Authority the answer cites, from the retrieved data (never from the model)."""

    citation: str
    source_url: str
    as_of_date: date
    kind: str
    case_name: str | None = None


@dataclass(frozen=True)
class Answer:
    """One answer. `text` is the full rendered text, ending with the Referral and the
    disclaimer. A declined answer has no citations and a `decline_reason`."""

    text: str
    kind: AnswerKind
    citations: tuple[CitedAuthority, ...] = ()
    declined: bool = False
    decline_reason: DeclineReason | None = None
    dropped_points: int = 0

    @property
    def as_of_dates(self) -> tuple[date, ...]:
        return tuple(sorted({c.as_of_date for c in self.citations}))
