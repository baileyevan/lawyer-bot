"""The user's state (brief R18, R19): the 50 states and DC, and which are Covered States."""

import difflib
import re
from dataclasses import dataclass

from lawyer_bot.retrieval import COVERED_STATES

STATE_NAMES: dict[str, str] = {
    "AL": "Alabama",
    "AK": "Alaska",
    "AZ": "Arizona",
    "AR": "Arkansas",
    "CA": "California",
    "CO": "Colorado",
    "CT": "Connecticut",
    "DE": "Delaware",
    "DC": "District of Columbia",
    "FL": "Florida",
    "GA": "Georgia",
    "HI": "Hawaii",
    "ID": "Idaho",
    "IL": "Illinois",
    "IN": "Indiana",
    "IA": "Iowa",
    "KS": "Kansas",
    "KY": "Kentucky",
    "LA": "Louisiana",
    "ME": "Maine",
    "MD": "Maryland",
    "MA": "Massachusetts",
    "MI": "Michigan",
    "MN": "Minnesota",
    "MS": "Mississippi",
    "MO": "Missouri",
    "MT": "Montana",
    "NE": "Nebraska",
    "NV": "Nevada",
    "NH": "New Hampshire",
    "NJ": "New Jersey",
    "NM": "New Mexico",
    "NY": "New York",
    "NC": "North Carolina",
    "ND": "North Dakota",
    "OH": "Ohio",
    "OK": "Oklahoma",
    "OR": "Oregon",
    "PA": "Pennsylvania",
    "RI": "Rhode Island",
    "SC": "South Carolina",
    "SD": "South Dakota",
    "TN": "Tennessee",
    "TX": "Texas",
    "UT": "Utah",
    "VT": "Vermont",
    "VA": "Virginia",
    "WA": "Washington",
    "WV": "West Virginia",
    "WI": "Wisconsin",
    "WY": "Wyoming",
}

# Other names people type for DC.
_ALIASES = {"washington dc": "DC", "washington d c": "DC", "d c": "DC"}

# Codes that are also common English words ("hi", "ok", "me", "in", "or", "oh"). Typed as
# a code, they count only in upper case, so a greeting is not read as a state choice.
_WORD_CODES = frozenset({"HI", "OK", "ME", "IN", "OR", "OH"})


@dataclass(frozen=True)
class Jurisdiction:
    """The selected state: its code, its name and whether it is a Covered State."""

    code: str
    name: str
    covered: bool


# What `parse_state` returns: the state the user chose.
StateChoice = Jurisdiction


def _key(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace(".", " ")).strip().casefold()


_BY_KEY: dict[str, str] = {
    **{_key(name): code for code, name in STATE_NAMES.items()},
    **{code.casefold(): code for code in STATE_NAMES},
    **_ALIASES,
}


def jurisdiction(code: str) -> Jurisdiction:
    """The Jurisdiction for a two-letter state code (any case). Raises KeyError."""
    code = code.strip().upper()
    return Jurisdiction(code=code, name=STATE_NAMES[code], covered=code in COVERED_STATES)


def parse_state(text: str) -> StateChoice | None:
    """The state named by `text` (two-letter code or full name, any case, surrounding
    spaces and a trailing period ignored), or None. A code that is also a common word
    (`_WORD_CODES`) counts only in upper case: "OK" is Oklahoma, "ok" is None."""
    if not isinstance(text, str) or len(text) > 40:
        return None
    stripped = text.strip()
    if stripped.endswith("."):
        stripped = stripped[:-1]
    if "." in stripped and _key(stripped) not in _ALIASES:
        return None
    code = _BY_KEY.get(_key(stripped))
    if code in _WORD_CODES and len(stripped) == 2 and not stripped.isupper():
        return None
    return jurisdiction(code) if code else None


def word_code_state(text: str) -> StateChoice | None:
    """The state a bare common word stands for ("ok" -> Oklahoma) when `text` is one of
    `_WORD_CODES` typed in lower or title case, else None. Only plain ASCII letters count,
    so Unicode look-alikes are not read as codes. `parse_state` still refuses this text."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if stripped.endswith("."):
        stripped = stripped[:-1]
    if not stripped.isascii() or stripped.isupper() or stripped.upper() not in _WORD_CODES:
        return None
    return jurisdiction(stripped.upper())


# Names a near miss is compared with: full state names and the DC aliases, keyed.
_NEAR_KEYS: dict[str, str] = {
    **{_key(name): code for code, name in STATE_NAMES.items()},
    **_ALIASES,
}
_NEAR_CUTOFF = 0.8
_NEAR_TEXT = re.compile(r"[A-Za-z .]+")
# Ordinary words close to a state name that are never hinted ("Main" -> Maine,
# "Indians" -> Indiana, "Virgin" -> Virginia), keyed. Explicit words, no plural rule.
_NEAR_IGNORE = frozenset({"main", "mains", "indian", "indians", "virgin", "virgins"})


def near_state(text: str) -> StateChoice | None:
    """The one state whose full name (or a DC alias) closely matches `text`, for a "did
    you mean" hint ("Gorgia" -> Georgia), else None. Trailing "?", "." and "!" are ignored
    ("Gorgia?"). Only a guess: callers must never set the state from it. None for an exact
    match (`parse_state`), an ordinary word in `_NEAR_IGNORE`, fewer than 4 letters, text
    with anything but ASCII letters, spaces and periods, more than 40 characters, no name
    at or above `_NEAR_CUTOFF` ("Carolina"), or two states that match equally well."""
    if not isinstance(text, str) or len(text) > 40:
        return None
    text = text.strip().rstrip("?.!").strip()
    if not _NEAR_TEXT.fullmatch(text):
        return None
    if sum(ch.isalpha() for ch in text) < 4 or parse_state(text) is not None:
        return None
    key = _key(text)
    if key in _NEAR_IGNORE:
        return None
    best: dict[str, float] = {}
    for name, code in _NEAR_KEYS.items():
        score = difflib.SequenceMatcher(None, key, name).ratio()
        if score >= _NEAR_CUTOFF and score > best.get(code, 0.0):
            best[code] = score
    if not best:
        return None
    top = max(best.values())
    codes = [code for code, score in best.items() if score == top]
    return jurisdiction(codes[0]) if len(codes) == 1 else None
