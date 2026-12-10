"""Checks that a statement is supported by the text of the sources it cites (brief R2).

A source id only proves that a statement points at a retrieved piece. These checks test
the statement against that piece's text, so a statement written from the model's general
memory and pinned to an unrelated source is dropped:

- every duration (value, qualifier, unit), dollar amount and percentage in the statement
  must appear in a cited source, with number words read as digits and no unit conversion
  ("one month" never supports "30 days");
- the statement must share at least MIN_SHARED_STEMS content-word stems with its sources,
  and at least MIN_SHARED_FRACTION of its own content-word stems.

These are cheap lexical tests. They catch fabricated numbers and statements about another
topic; they cannot prove that a paraphrase on the same topic is faithful.
"""

import re
from collections.abc import Iterable

MIN_SHARED_STEMS = 2
MIN_SHARED_FRACTION = 0.30
STEM_CHARS = 6

_UNITS = ("hour", "day", "week", "month", "year")
_QUALIFIERS = ("business", "calendar", "working", "judicial", "consecutive", "full")

_ONES = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1000}
_NUMBER_VALUES = {**_ONES, **_TENS}
_ORDINAL_ONES = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
}
_ORDINAL_TENS = {f"{word[:-1]}ieth": value for word, value in _TENS.items()}
_ORDINALS = {
    **_ORDINAL_ONES,
    **_ORDINAL_TENS,
    **{
        f"{tens}{sep}{ones}": _TENS[tens] + value
        for tens in _TENS
        for ones, value in list(_ORDINAL_ONES.items())[:9]
        for sep in ("-", " ")
    },
}
_WORDS = "|".join(sorted([*_NUMBER_VALUES, *_SCALES], key=len, reverse=True))
# A run of number words: "thirty", "twenty-one", "one hundred eighty", "two thousand".
_NUMBER_RUN = re.compile(r"\b(?:" + _WORDS + r")(?:[\s-]+(?:" + _WORDS + r"))*\b")
_DASHES = str.maketrans(dict.fromkeys("‐‑‒–—―−", "-"))
# "(2)", "(a)", "(30)", "(thirty)": subsection markers and the number repeated in
# "thirty (30) days" or "30 (thirty) days".
_PAREN_MARKER = re.compile(
    r"\(\s*(?:[0-9a-z]{1,4}|(?:" + _WORDS + r")(?:[\s-]+(?:" + _WORDS + r"))*)\s*\)"
)
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_DIGIT_ORDINAL = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b")
_UNIT_AHEAD = (
    r"(?=[\s-]+(?:(?:" + "|".join(_QUALIFIERS) + r")[\s-]+)?(?:" + "|".join(_UNITS) + r")s?\b)"
)
# "the thirtieth day", "the twenty-first day": ordinal words before a unit.
_ORDINAL_WORD = re.compile(
    r"\b(" + "|".join(sorted(_ORDINALS, key=len, reverse=True)) + r")\b" + _UNIT_AHEAD
)
# "a year", "an hour", "a business day": one unit. Not "a year-to-year tenancy" or "a
# month-to-month lease", which name a kind of tenancy rather than a duration.
_ARTICLE = re.compile(
    r"\ban?\b(?=[\s-]+(?:(?:"
    + "|".join(_QUALIFIERS)
    + r")[\s-]+)?(?:"
    + "|".join(_UNITS)
    + r")s?\b(?!-to-))"
)
# Before "a/an <unit>", these make it a rate, not a duration: "$5.15 an hour",
# "5 dollars a day", "per a year".
_RATE_BEFORE = re.compile(r"(?:\$\s?\d+(?:\.\d+)?|\b\d+(?:\.\d+)?\s+dollars?|\bper)\s+$")
_RATE_LOOKBACK_CHARS = 40
# "twice", "double", "triple", "treble" the amount, as "N times". Not "double-check".
_MULTIPLIER_WORDS = re.compile(r"\b(twice|double|triple|treble)\b(?!-[a-z])")
_MULTIPLIER_VALUES = {"twice": "2", "double": "2", "triple": "3", "treble": "3"}

_DURATION = re.compile(
    r"\b(\d+(?:\.\d+)?)[\s-]+(?:("
    + "|".join(_QUALIFIERS)
    + r")[\s-]+)?("
    + "|".join(_UNITS)
    + r")s?\b"
)
_MONEY = re.compile(r"\$\s?(\d+(?:\.\d+)?)|\b(\d+(?:\.\d+)?)\s+dollars?\b")
_TIMES = re.compile(r"\b(\d+(?:\.\d+)?)\s+times\b")
_PERCENT = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent\b)")

STOPWORDS = frozenset(
    """
    a about above after again against all also an and any are as at be because been
    before being below between both but by can could did do does doing done down during
    each either even every few for from further generally had has have having he her here
    hers him his how however i if in into is it its itself just law laws legal less let
    may might more most must my neither no nor not now of off on once one only or other
    our out over own per same shall she should so some such than that the their them then
    there these they this those through to too under until up upon usually very was we
    were what when where whether which while who whom why will with within without would
    you your user users person people someone state states georgia california texas
    federal code section sections typically often specific certain include includes
    including example
    """.split()
)
_WORD = re.compile(r"[a-z]+")
_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "ions", "ion", "ed", "es", "s")


def _run_value(words: str) -> str:
    total = current = 0
    for word in re.split(r"[\s-]+", words):
        if word in _NUMBER_VALUES:
            current += _NUMBER_VALUES[word]
        elif word == "hundred":
            current = (current or 1) * 100
        else:  # thousand
            total += (current or 1) * 1000
            current = 0
    return str(total + current)


def _number_words(text: str) -> str:
    text = _ORDINAL_WORD.sub(lambda m: str(_ORDINALS[m.group(1)]), text)
    return _NUMBER_RUN.sub(lambda m: _run_value(m.group()), text)


def _one_unit(match: re.Match[str], text: str) -> str:
    """ "1" for "a"/"an" before a unit, unless a money amount or "per" comes before it."""
    before = text[max(0, match.start() - _RATE_LOOKBACK_CHARS) : match.start()]
    return match.group() if _RATE_BEFORE.search(before) else "1"


def normalise_numbers(text: str) -> str:
    """Lower case, one kind of dash, number words and ordinals as digits ("one hundred
    eighty" is 180, "the 30th day" and "the thirtieth day" are 30 day), "a year" as one
    year, "twice"/"double"/"triple" as N times, no subsection markers and no thousands
    separators."""
    text = text.casefold().translate(_DASHES)
    text = _PAREN_MARKER.sub(" ", text)
    text = _THOUSANDS.sub("", text)
    text = _DIGIT_ORDINAL.sub(r"\1", text)
    text = _number_words(text)
    text = _ARTICLE.sub(lambda match: _one_unit(match, text), text)
    return _MULTIPLIER_WORDS.sub(lambda m: f"{_MULTIPLIER_VALUES[m.group(1)]} times", text)


def _value(raw: str) -> str:
    return raw.rstrip("0").rstrip(".") if "." in raw else raw.lstrip("0") or "0"


def quantities(text: str) -> set[tuple[str, ...]]:
    """The durations, dollar amounts, percentages and multipliers in the text."""
    text = normalise_numbers(text)
    found: set[tuple[str, ...]] = set()
    for match in _DURATION.finditer(text):
        found.add(("duration", _value(match.group(1)), match.group(2) or "", match.group(3)))
    for match in _MONEY.finditer(text):
        found.add(("money", _value(match.group(1) or match.group(2))))
    for match in _TIMES.finditer(text):
        found.add(("times", _value(match.group(1))))
    for match in _PERCENT.finditer(text):
        found.add(("percent", _value(match.group(1))))
    return found


def has_duration(text: str) -> bool:
    return any(item[0] == "duration" for item in quantities(text))


def quantities_supported(text: str, sources: Iterable[str]) -> bool:
    """Whether every duration, dollar amount, percentage and multiplier in the text is in
    a source."""
    wanted = quantities(text)
    if not wanted:
        return True
    available: set[tuple[str, ...]] = set()
    for source in sources:
        available |= quantities(source)
    return wanted <= available


def stem(word: str) -> str:
    """A crude stem: a common suffix removed ("ies" read as "y"), cut to STEM_CHARS."""
    if word.endswith(("ies", "ied")) and len(word) > 4:
        word = word[:-3] + "y"
    else:
        for suffix in _SUFFIXES:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[: -len(suffix)]
                break
    return word[:STEM_CHARS]


def content_stems(text: str) -> set[str]:
    """Stems of the words that carry meaning (numbers, short words and stopwords left out)."""
    words = _WORD.findall(normalise_numbers(text))
    return {stem(word) for word in words if len(word) >= 3 and word not in STOPWORDS}


def overlap(text: str, sources: Iterable[str]) -> tuple[int, float]:
    """How many of the text's content stems are in the sources, and what share."""
    own = content_stems(text)
    if not own:
        return 0, 0.0
    available: set[str] = set()
    for source in sources:
        available |= content_stems(source)
    shared = len(own & available)
    return shared, shared / len(own)


def words_supported(text: str, sources: Iterable[str]) -> bool:
    shared, fraction = overlap(text, list(sources))
    return shared >= MIN_SHARED_STEMS and fraction >= MIN_SHARED_FRACTION


def supported(text: str, sources: Iterable[str]) -> bool:
    """Whether the statement passes both grounding checks against its sources' text."""
    sources = list(sources)
    return quantities_supported(text, sources) and words_supported(text, sources)
