"""Rule-based routing of a message (brief R20, R21): out of scope, a situation or a question.

Pure and deterministic, with no model involved, so the same message always takes the same
path whichever answering model is configured. The keyword lists are module constants;
each entry is a phrase matched on word boundaries, case-insensitively.
"""

import re
from dataclasses import dataclass
from typing import Literal

RouteKind = Literal["out_of_scope", "situation", "question"]

# Topic groups outside the Practice Areas (brief: Out of scope), with their phrases.
CRIMINAL_PHRASES: tuple[str, ...] = (
    "was arrested",
    "were arrested",
    "been arrested",
    "got arrested",
    "get arrested",
    "arrested for",
    "charged with",
    "criminal charge",
    "criminal charges",
    "criminal record",
    "felony",
    "misdemeanor",
    "dui arrest",
    "dwi arrest",
    "dui charge",
    "dwi charge",
    "probation",
    "parole",
    "plea deal",
    "public defender",
    "shoplifting",
    "bail",
)
TRAFFIC_PHRASES: tuple[str, ...] = (
    "speeding ticket",
    "traffic ticket",
    "parking ticket",
    "red light ticket",
    "points on my license",
    "points on license",
    "points on his license",
    "points on her license",
    "points on their license",
    "traffic court",
)
FAMILY_PHRASES: tuple[str, ...] = (
    "divorce",
    "custody",
    "child support",
    "alimony",
    "spousal support",
    "adoption",
    "adopt a child",
    "visitation rights",
    "prenup",
    "prenuptial",
)
NICHE_PHRASES: tuple[str, ...] = (
    "patent",
    "patents",
    "trademark",
    "trademarks",
    "copyright",
    "copyrights",
    "property tax",
    "income tax",
    "tax return",
    "irs",
    "immigration",
    # Not "visa" alone: "my Visa card" is a consumer problem.
    "work visa",
    "student visa",
    "tourist visa",
    "visa application",
    "visa status",
    "green card",
    "deportation",
    "bankruptcy",
    "maritime",
    "probate",
)
ORDINANCE_PHRASES: tuple[str, ...] = (
    "ordinance",
    "ordinances",
    "zoning",
    "city code",
    "county code",
    "hoa rules",
)

# Group label shown in the decline (AC13a) -> phrases.
OUT_OF_SCOPE_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("criminal law", CRIMINAL_PHRASES),
    ("traffic tickets", TRAFFIC_PHRASES),
    ("family law", FAMILY_PHRASES),
    ("niche areas such as tax, patents and immigration", NICHE_PHRASES),
    ("city and county ordinances", ORDINANCE_PHRASES),
)

# Practice Area guesses, in the order they are tried.
PRACTICE_AREA_PHRASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "landlord_tenant",
        (
            "landlord",
            "tenant",
            "lease",
            "rent",
            "rented",
            "renting",
            "apartment",
            "security deposit",
            "eviction",
            "evict",
            "evicted",
        ),
    ),
    (
        "employment",
        (
            "employer",
            "employee",
            "job",
            "boss",
            "manager",
            "fired",
            "paycheck",
            "overtime",
            "wage",
            "wages",
            "minimum wage",
            "promotion",
            "work for",
            "worked",
        ),
    ),
    (
        "debt_consumer",
        (
            "debt",
            "debt collector",
            "collector",
            "creditor",
            "credit card",
            "credit report",
            "repossessed",
            "repossession",
            "repossess",
            "lender",
            "loan",
            "garnished",
            "garnishment",
            "scam",
            "dealer",
            "contractor",
            "lied",
            "deceptive",
        ),
    ),
    (
        "personal_injury",
        (
            "accident",
            "crash",
            "crashed",
            "injury",
            "injuries",
            "injured",
            "hurt",
            "slipped",
            "fell",
            "hit by",
            "hit my",
            "hit me",
            "wrongful death",
            "killed",
            "negligence",
            "emotional distress",
        ),
    ),
)

FIRST_PERSON = ("i", "i'm", "i've", "i'd", "i'll", "my", "me", "we", "our", "us")

# "Should I sue?", "Is it worth taking to court?", "Do I have a case?" and the like.
ASSESSMENT_PATTERNS: tuple[str, ...] = (
    r"\bshould\s+(?:i|we)\s+(?:sue|file|fight|go\s+to\s+court|take\b"
    r"[^.?!]{0,40}?\bto\s+court)",
    r"\b(?:is|would)\s+(?:it|this|that)\s+(?:be\s+)?worth\s+(?:it\b|suing|filing|fighting|"
    r"pursuing|going\s+to\s+court|taking\b[^.?!]{0,40}?\bto\s+court)",
    r"\bworth\s+(?:suing|taking\b[^.?!]{0,40}?\bto\s+court|going\s+to\s+court)",
    r"\bdo\s+(?:i|we)\s+have\s+a\s+(?:good\s+|strong\s+)?(?:case|claim)\b",
    r"\bcan\s+(?:i|we)\s+sue\b",
    r"\bwould\s+(?:i|we)\s+win\b",
    r"\bchances?\s+of\s+winning\b",
)


@dataclass(frozen=True)
class Route:
    kind: RouteKind
    wants_assessment: bool = False
    out_of_scope_reason: str | None = None
    practice_area: str | None = None


_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})


def _phrase_pattern(phrases: tuple[str, ...]) -> re.Pattern[str]:
    parts = sorted((r"\s+".join(map(re.escape, p.split())) for p in phrases), key=len)
    return re.compile(r"(?<![\w'])(?:" + "|".join(reversed(parts)) + r")(?![\w'])", re.I)


_OUT_OF_SCOPE = tuple((label, _phrase_pattern(phrases)) for label, phrases in OUT_OF_SCOPE_GROUPS)
_AREAS = tuple((area, _phrase_pattern(phrases)) for area, phrases in PRACTICE_AREA_PHRASES)
_FIRST_PERSON = _phrase_pattern(FIRST_PERSON)
_ASSESSMENT = tuple(re.compile(pattern, re.I) for pattern in ASSESSMENT_PATTERNS)
# A sentence ends at ., ! or ? followed by whitespace (or at the end of the text).
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


def sentences(text: str) -> list[str]:
    """The sentences of the text, stripped, empty ones left out."""
    return [s.strip() for s in _SENTENCE_BREAK.split(text) if s.strip()]


def out_of_scope_reason(text: str) -> str | None:
    """The topic group the message falls in, if it is outside the Practice Areas."""
    for label, pattern in _OUT_OF_SCOPE:
        if pattern.search(text):
            return label
    return None


def practice_area(text: str) -> str | None:
    """A keyword guess at the Practice Area, or None."""
    for area, pattern in _AREAS:
        if pattern.search(text):
            return area
    return None


def describes_a_situation(text: str) -> bool:
    """Whether a sentence that is not a question has a first-person word."""
    return any(
        not sentence.endswith("?") and _FIRST_PERSON.search(sentence)
        for sentence in sentences(text)
    )


def wants_assessment(text: str) -> bool:
    return any(pattern.search(text) for pattern in _ASSESSMENT)


def route(message: str) -> Route:
    """Out of scope, a situation (the user's own facts) or a question. Pure."""
    text = message.translate(_APOSTROPHES)
    reason = out_of_scope_reason(text)
    if reason is not None:
        return Route(kind="out_of_scope", out_of_scope_reason=reason)
    kind: RouteKind = "situation" if describes_a_situation(text) else "question"
    return Route(
        kind=kind,
        wants_assessment=wants_assessment(text),
        practice_area=practice_area(text),
    )
