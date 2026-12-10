"""The Opinion selection settings (R10, ADR 0002): courts, limits and keywords.

They live in the reviewable `opinion_selection.toml`, which is validated on load. Any
error names the entry and exits with code 2.
"""

import re
import tomllib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from lawyer_bot.ingest.errors import InputError
from lawyer_bot.ingest.scope import PRACTICE_AREAS

COVERED_STATES = ("GA", "CA", "TX")
JURISDICTIONS = ("federal", *COVERED_STATES)
LEVELS = ("state_supreme", "state_appellate", "federal_appellate")
COURT_ID_RE = re.compile(r"^[a-z0-9]+$")
LIMIT_DEFAULTS = {
    "per_statute_limit": 20,
    "per_keyword_limit": 25,
    "min_mentions": 2,
    "max_piece_chars": 3000,
    "min_text_chars": 500,
}
TOP_KEYS = {"limits", "criminal_case_name_patterns", "court", "keyword"}
COURT_KEYS = {"id", "jurisdiction", "level", "covered_states", "note"}
KEYWORD_KEYS = {"phrase", "practice_area", "states", "note"}


@dataclass(frozen=True)
class Court:
    id: str
    jurisdiction: str  # "GA", "CA", "TX" or "federal"
    level: str
    covered_states: tuple[str, ...]


@dataclass(frozen=True)
class Keyword:
    phrase: str
    practice_area: str
    states: tuple[str, ...]
    pattern: re.Pattern[str]

    def count(self, text: str) -> int:
        return sum(1 for _ in self.pattern.finditer(text))


@dataclass(frozen=True)
class SelectionConfig:
    courts: dict[str, Court]
    keywords: list[Keyword]
    criminal_patterns: list[re.Pattern[str]]
    per_statute_limit: int = 20
    per_keyword_limit: int = 25
    min_mentions: int = 2
    max_piece_chars: int = 3000
    min_text_chars: int = 500

    def is_criminal(self, case_name: str) -> bool:
        return any(p.search(case_name) for p in self.criminal_patterns)


def phrase_pattern(phrase: str) -> re.Pattern[str]:
    """Whole words, any case, any whitespace between the words."""
    words = [re.escape(w) for w in phrase.split()]
    return re.compile(r"(?<!\w)" + r"\s+".join(words) + r"(?!\w)", re.IGNORECASE)


def _states(value: object, where: str) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or not value
        or any(s not in COVERED_STATES for s in value)
        or len(set(value)) != len(value)
    ):
        raise InputError(f"{where}: states must list one or more of {', '.join(COVERED_STATES)}")
    return tuple(value)


def _court(raw: object, index: int) -> Court:
    where = f"court entry {index}"
    if not isinstance(raw, dict):
        raise InputError(f"{where} is not a table")
    court_id = raw.get("id")
    if isinstance(court_id, str) and court_id:
        where = f"court {court_id}"
    unknown = set(raw) - COURT_KEYS
    if unknown:
        raise InputError(f"{where}: unknown key(s) {', '.join(sorted(unknown))}")
    if not isinstance(court_id, str) or not COURT_ID_RE.match(court_id):
        raise InputError(f"{where}: id must be a CourtListener court id such as ga or ca11")
    jurisdiction = raw.get("jurisdiction")
    if jurisdiction not in JURISDICTIONS:
        raise InputError(
            f"{where}: unknown Jurisdiction {jurisdiction!r}; "
            f"expected one of {', '.join(JURISDICTIONS)}"
        )
    level = raw.get("level")
    if level not in LEVELS:
        raise InputError(f"{where}: level must be one of {', '.join(LEVELS)}")
    if jurisdiction == "federal":
        if level != "federal_appellate":
            raise InputError(f"{where}: a federal court must have level federal_appellate")
        covered = _states(raw.get("covered_states"), where)
    else:
        if level == "federal_appellate":
            raise InputError(f"{where}: a state court cannot have level federal_appellate")
        if "covered_states" in raw and raw["covered_states"] != [jurisdiction]:
            raise InputError(f"{where}: a state court covers only its own state")
        covered = (str(jurisdiction),)
    return Court(court_id, str(jurisdiction), str(level), covered)


def _keyword(raw: object, index: int) -> Keyword:
    where = f"keyword entry {index}"
    if not isinstance(raw, dict):
        raise InputError(f"{where} is not a table")
    phrase = raw.get("phrase")
    if isinstance(phrase, str) and phrase.strip():
        where = f"keyword {phrase.strip()!r}"
    unknown = set(raw) - KEYWORD_KEYS
    if unknown:
        raise InputError(f"{where}: unknown key(s) {', '.join(sorted(unknown))}")
    if not isinstance(phrase, str) or not phrase.strip():
        raise InputError(f"{where}: phrase is empty")
    area = raw.get("practice_area")
    if area not in PRACTICE_AREAS:
        raise InputError(
            f"{where}: unknown Practice Area {area!r}; expected one of {', '.join(PRACTICE_AREAS)}"
        )
    states = _states(raw["states"], where) if "states" in raw else COVERED_STATES
    phrase = " ".join(phrase.split())
    return Keyword(phrase, str(area), states, phrase_pattern(phrase))


def _limits(raw: object) -> dict[str, int]:
    if raw is None:
        return dict(LIMIT_DEFAULTS)
    if not isinstance(raw, dict):
        raise InputError("[limits] is not a table")
    unknown = set(raw) - set(LIMIT_DEFAULTS)
    if unknown:
        raise InputError(f"[limits]: unknown key(s) {', '.join(sorted(unknown))}")
    limits = dict(LIMIT_DEFAULTS)
    for key, value in raw.items():
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise InputError(f"[limits]: {key} must be a positive whole number")
        limits[key] = value
    if limits["min_text_chars"] > limits["max_piece_chars"]:
        raise InputError("[limits]: min_text_chars cannot exceed max_piece_chars")
    return limits


def _patterns(raw: object) -> list[re.Pattern[str]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise InputError("criminal_case_name_patterns must be a list of regular expressions")
    patterns = []
    for value in raw:
        if not isinstance(value, str) or not value:
            raise InputError("criminal_case_name_patterns: a pattern is empty")
        try:
            patterns.append(re.compile(value))
        except re.error as exc:
            raise InputError(f"criminal_case_name_patterns: {value!r} is invalid: {exc}") from exc
    return patterns


def parse_selection(text: str, source: str = "opinion selection") -> SelectionConfig:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise InputError(f"{source} is not valid TOML: {exc}") from exc
    unknown = set(data) - TOP_KEYS
    if unknown:
        raise InputError(f"{source}: unknown key(s) {', '.join(sorted(unknown))}")
    raw_courts, raw_keywords = data.get("court"), data.get("keyword")
    if not isinstance(raw_courts, list) or not raw_courts:
        raise InputError(f"{source} has no [[court]] tables")
    if not isinstance(raw_keywords, list) or not raw_keywords:
        raise InputError(f"{source} has no [[keyword]] tables")
    courts: dict[str, Court] = {}
    for index, raw in enumerate(raw_courts, start=1):
        court = _court(raw, index)
        if court.id in courts:
            raise InputError(f"court {court.id} is listed twice")
        courts[court.id] = court
    keywords = [_keyword(raw, i) for i, raw in enumerate(raw_keywords, start=1)]
    phrases = [k.phrase.lower() for k in keywords]
    for phrase in phrases:
        if phrases.count(phrase) > 1:
            raise InputError(f"keyword {phrase!r} is listed twice")
    return SelectionConfig(
        courts=courts,
        keywords=keywords,
        criminal_patterns=_patterns(data.get("criminal_case_name_patterns")),
        **_limits(data.get("limits")),
    )


def load_selection(path: Path | None = None) -> SelectionConfig:
    """The packaged opinion_selection.toml, unless a path is given."""
    if path is not None:
        return parse_selection(path.read_text(encoding="utf-8"), path.name)
    text = (
        resources.files("lawyer_bot.ingest").joinpath("opinion_selection.toml").read_text("utf-8")
    )
    return parse_selection(text, "opinion_selection.toml")
