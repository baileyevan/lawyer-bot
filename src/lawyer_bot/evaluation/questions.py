"""The evaluation question set (brief R25): models, loader, citation formats.

The set is a reviewed TOML file (`test_set.toml`, packaged next to this module). It is
parsed with `tomllib` and validated here; nothing in it is executed. Every problem is
reported as a `QuestionSetError` whose message names the question id and the field.
"""

import re
import tomllib
import unicodedata
from importlib import resources
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from lawyer_bot.ingest.scope import PRACTICE_AREAS
from lawyer_bot.retrieval import COVERED_STATES
from lawyer_bot.retrieval.query import MAX_QUERY_CHARS

QUESTION_SET_NAME = "test_set.toml"

Kind = Literal["statute", "regulation", "opinion"]
Jurisdiction = Literal["federal", "GA", "CA", "TX"]
QuestionType = Literal["direct", "intake", "issue_assessment", "out_of_scope"]

QUESTION_TYPES: tuple[str, ...] = ("direct", "intake", "issue_assessment", "out_of_scope")
IN_SCOPE_TYPES: tuple[str, ...] = ("direct", "intake", "issue_assessment")

ID_RE = re.compile(r"^(GA|CA|TX)-(PI|LT|DC|EM|OOS)-\d{2}$")
# The middle part of a question id, per Practice Area (`OOS` for out-of-scope questions).
AREA_CODES = {
    "personal_injury": "PI",
    "landlord_tenant": "LT",
    "debt_consumer": "DC",
    "employment": "EM",
}
OUT_OF_SCOPE_CODE = "OOS"

_CA_CODES = r"(?:Civ\. Code|Code Civ\. Proc\.|Lab\. Code|Gov\. Code|Veh\. Code)"
_TX_CODES = r"(?:Prop\.|Civ\. Prac\. & Rem\.|Fin\.|Bus\. & Com\.|Lab\.|Transp\.)"
_GA_REPORTERS = r"(?:Ga\.|Ga\. App\.|S\.E\.|S\.E\.2d)"
_CA_REPORTERS = (
    r"(?:Cal\.|Cal\. (?:2d|3d|4th|5th)|Cal\. App\.|Cal\. App\. (?:2d|3d|4th|5th)"
    r"|P\.|P\.2d|P\.3d|Cal\. Rptr\.|Cal\. Rptr\. (?:2d|3d))"
)
_TX_REPORTERS = r"(?:S\.W\.|S\.W\.2d|S\.W\.3d|Tex\.)"

# Canonical citation formats, per (kind, Jurisdiction). A pair with no entry has no
# canonical format yet (state Regulations; federal Opinions, which R10 never ingests).
CITATION_FORMATS: dict[tuple[str, str], re.Pattern[str]] = {
    ("statute", "GA"): re.compile(r"^O\.C\.G\.A\. § \d+[A-Z]?-\d+[A-Z]?-\d+(\.\d+)?$"),
    ("statute", "CA"): re.compile(rf"^Cal\. {_CA_CODES} § \d+(\.\d+)*$"),
    ("statute", "TX"): re.compile(rf"^Tex\. {_TX_CODES} Code § \d+\.\d+[A-Z]?$"),
    ("statute", "federal"): re.compile(r"^\d+ U\.S\.C\. § \d+[a-z]*(-\d+[a-z]*)?$"),
    ("regulation", "federal"): re.compile(r"^\d+ C\.F\.R\. § \d+\.\d+$"),
    ("opinion", "GA"): re.compile(rf"^\d+ {_GA_REPORTERS} \d+$"),
    ("opinion", "CA"): re.compile(rf"^\d+ {_CA_REPORTERS} \d+$"),
    ("opinion", "TX"): re.compile(rf"^\d+ {_TX_REPORTERS} \d+$"),
}

_DOT_NOT_BETWEEN_DIGITS = re.compile(r"(?<!\d)\.|\.(?!\d)")
_SPACE_OR_COMMA = re.compile(r"[\s,]+")
# Hyphen, non-breaking hyphen, figure dash, en dash, em dash, horizontal bar, minus sign.
_DASHES = str.maketrans(dict.fromkeys("‐‑‒–—―−", "-"))
_CODE_ANN = re.compile(r"\bcode\s+ann\b")
_GA_CODE = re.compile(r"^ga\s+code\b")


def normalise_citation(citation: str) -> str:
    """A matching key for a citation: NFKC, casefolded, dashes made `-`, `§` dropped,
    "Code Ann." read as "Code", "Ga. Code" read as "O.C.G.A.", and whitespace, commas and
    every `.` not between two digits removed. `13 Cal.3d 804` and `13 Cal. 3d 804` give the
    same key, as do `15 U.S.C. § 1692g` and `15 USC 1692g`; `§ 1950.5` keeps its decimal
    point."""
    text = unicodedata.normalize("NFKC", citation).casefold().translate(_DASHES)
    text = text.replace("§", " ")
    text = _DOT_NOT_BETWEEN_DIGITS.sub("", text).strip()
    text = _CODE_ANN.sub("code", text)
    text = _GA_CODE.sub("ocga", text)
    return _SPACE_OR_COMMA.sub("", text)


class QuestionSetError(Exception):
    """The question set is missing or invalid. The message is safe to print."""


class ExpectedAuthority(BaseModel):
    """An Authority a good answer to the question should cite."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    citation: str = Field(min_length=1)
    kind: Kind
    jurisdiction: Jurisdiction
    case_name: str | None = None
    needs_review: bool = False
    why: str = Field(min_length=1)

    @field_validator("citation", "why", "case_name")
    @classmethod
    def _one_trimmed_line(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if value != value.strip() or "\n" in value or not value:
            raise ValueError("must be one non-empty line with no surrounding spaces")
        return value


class EvalQuestion(BaseModel):
    """One question of the set, with its expected Authorities."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    state: str
    practice_area: str | None = None
    question_type: QuestionType
    question: str
    landmark: bool = False
    notes: str | None = None
    expected: tuple[ExpectedAuthority, ...] = ()

    @field_validator("id")
    @classmethod
    def _id_format(cls, value: str) -> str:
        if not ID_RE.match(value):
            raise ValueError("must look like GA-PI-01 (state, PI/LT/DC/EM/OOS, two digits)")
        return value

    @field_validator("state")
    @classmethod
    def _covered_state(cls, value: str) -> str:
        if value not in COVERED_STATES:
            raise ValueError(f"must be one of {', '.join(COVERED_STATES)}")
        return value

    @field_validator("practice_area")
    @classmethod
    def _known_area(cls, value: str | None) -> str | None:
        if value is not None and value not in PRACTICE_AREAS:
            raise ValueError(f"must be one of {', '.join(PRACTICE_AREAS)}")
        return value

    @field_validator("question")
    @classmethod
    def _question_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        if len(value) > MAX_QUERY_CHARS:
            raise ValueError(f"must be at most {MAX_QUERY_CHARS:,} characters")
        return value

    @property
    def in_scope(self) -> bool:
        return self.question_type != "out_of_scope"


def _where(raw: object, index: int) -> str:
    if isinstance(raw, dict) and isinstance(raw.get("id"), str) and raw["id"].strip():
        return f"question {raw['id']}"
    return f"question #{index}"


def _field_name(loc: tuple[int | str, ...]) -> str:
    name = ""
    for part in loc:
        if isinstance(part, int):
            name += f"[{part + 1}]"
        else:
            name += f".{part}" if name else str(part)
    return name or "question"


def _structure(question: EvalQuestion) -> None:
    """Rules across fields (AC2). Raises QuestionSetError."""
    where = f"question {question.id}"
    id_state, id_area, _ = question.id.split("-")
    if id_state != question.state:
        raise QuestionSetError(f"{where}: state {question.state} does not match the id")
    if question.in_scope:
        if question.practice_area is None:
            raise QuestionSetError(f"{where}: practice_area is required for in-scope questions")
        if AREA_CODES[question.practice_area] != id_area:
            raise QuestionSetError(f"{where}: practice_area does not match the id ({id_area})")
        if not question.expected:
            raise QuestionSetError(f"{where}: expected must list at least one Authority")
    else:
        if question.practice_area is not None:
            raise QuestionSetError(f"{where}: practice_area must be absent for out_of_scope")
        if id_area != OUT_OF_SCOPE_CODE:
            raise QuestionSetError(f"{where}: id of an out_of_scope question must use OOS")
        if question.expected:
            raise QuestionSetError(f"{where}: expected must be empty for out_of_scope")
    for number, item in enumerate(question.expected, start=1):
        field = f"{where}: expected[{number}]"
        if item.jurisdiction not in (question.state, "federal"):
            raise QuestionSetError(
                f"{field}.jurisdiction must be {question.state} or federal (R15), "
                f"not {item.jurisdiction}"
            )
        if item.kind == "opinion":
            if item.jurisdiction == "federal":
                raise QuestionSetError(f"{field}.jurisdiction: Opinions cannot be federal (R10)")
            if not item.case_name:
                raise QuestionSetError(f"{field}.case_name is required for Opinions")
        pattern = CITATION_FORMATS.get((item.kind, item.jurisdiction))
        if pattern is None:
            raise QuestionSetError(
                f"{field}.citation: no canonical format for a {item.jurisdiction} {item.kind}"
            )
        if not pattern.match(item.citation):
            raise QuestionSetError(
                f"{field}.citation {item.citation!r} is not in the canonical "
                f"{item.jurisdiction} {item.kind} format"
            )
    if question.landmark and not any(item.kind == "opinion" for item in question.expected):
        raise QuestionSetError(f"{where}: landmark is true but no expected Authority is an Opinion")


def parse_question_set(text: str, source: str = QUESTION_SET_NAME) -> list[EvalQuestion]:
    """Parse and validate the TOML text of a question set."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise QuestionSetError(f"{source} is not valid TOML: {exc}") from exc
    unknown = set(data) - {"question"}
    if unknown:
        raise QuestionSetError(f"{source}: unknown top-level key(s) {', '.join(sorted(unknown))}")
    raw_questions = data.get("question")
    if not isinstance(raw_questions, list) or not raw_questions:
        raise QuestionSetError(f"{source} has no [[question]] tables")
    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_questions, start=1):
        where = _where(raw, index)
        try:
            question = EvalQuestion.model_validate(raw)
        except ValidationError as exc:
            error = exc.errors(include_input=False, include_url=False)[0]
            raise QuestionSetError(f"{where}: {_field_name(error['loc'])}: {error['msg']}") from exc
        if question.id in seen:
            raise QuestionSetError(f"{where}: id is used by more than one question")
        seen.add(question.id)
        _structure(question)
        questions.append(question)
    return questions


def load_question_set(path: Path | None = None) -> list[EvalQuestion]:
    """The question set from `path`, or the packaged `test_set.toml` when None."""
    if path is None:
        source = QUESTION_SET_NAME
        resource = resources.files("lawyer_bot.evaluation").joinpath(QUESTION_SET_NAME)
        try:
            text = resource.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise QuestionSetError(f"cannot read the packaged {source}") from exc
    else:
        source = path.name
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise QuestionSetError(f"{path} is not UTF-8 text") from exc
        except OSError as exc:
            raise QuestionSetError(f"cannot read {path}: {exc.strerror or exc}") from exc
    return parse_question_set(text, source)


__all__ = [
    "AREA_CODES",
    "CITATION_FORMATS",
    "IN_SCOPE_TYPES",
    "QUESTION_TYPES",
    "EvalQuestion",
    "ExpectedAuthority",
    "QuestionSetError",
    "load_question_set",
    "normalise_citation",
    "parse_question_set",
]
