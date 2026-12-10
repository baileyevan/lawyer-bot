"""Find citations of Corpus Statutes in Opinion text (rule (a) of R10, ADR 0002).

CourtListener's citation data covers only Opinion-to-Opinion citations, so Statute
citations are found with per-Jurisdiction patterns. Only Georgia has a pattern so far;
the California, Texas and federal patterns come with the runs that load those Statutes.
"""

import re
from collections.abc import Callable, Iterable

GA_NUMBER = r"\d+[A-Z]?-\d+[A-Z]?-\d+(?:\.\d+)?"
_GA_SUBSECTIONS = r"(?:\s*\([A-Za-z0-9]{1,4}\))*"
_GA_SEPARATOR = r"\s*(?:,\s*(?:and\s+|or\s+)?|\s(?:and|or|through|to)\s+|&\s*)(?:§\s*)?"
GA_CITATION_RE = re.compile(
    r"(?:O\.\s?C\.\s?G\.\s?A\.|\bOCGA|\bGa\.\s?Code\s?Ann\.)\s*§§?\s*"
    rf"(?P<numbers>{GA_NUMBER}{_GA_SUBSECTIONS}(?:{_GA_SEPARATOR}{GA_NUMBER}{_GA_SUBSECTIONS})*)"
)
GA_NUMBER_RE = re.compile(rf"(?<![\w.-]){GA_NUMBER}(?![\w-])")


def ga_canonical(number: str) -> str:
    """The Corpus citation for a Georgia section number (`044-7-34` -> `O.C.G.A. § 44-7-34`)."""
    title, rest = number.split("-", 1)
    return f"O.C.G.A. § {int(title)}-{rest.upper()}"


def find_ga(text: str) -> set[str]:
    """Canonical O.C.G.A. citations in `text` (lists match each number; ranges are not
    expanded; subsections are ignored)."""
    found: set[str] = set()
    for match in GA_CITATION_RE.finditer(text):
        for number in GA_NUMBER_RE.findall(match.group("numbers")):
            found.add(ga_canonical(number))
    return found


def find_ga_in_query(text: str) -> list[str]:
    """Canonical O.C.G.A. citations typed in a search query, in the order they appear,
    without repeats. Unlike `find_ga`, a bare section number (`44-7-34`, `§ 44-7-34(a)`)
    counts too, because a person searching often leaves out the code's name. A number
    that is not in the Corpus (a date such as `2020-01-15`) simply matches nothing later.
    """
    found: dict[str, None] = {}
    # Every number of a full citation is also a bare number, so one pass over all bare
    # numbers finds both kinds in text order.
    for match in GA_NUMBER_RE.finditer(text):
        found.setdefault(ga_canonical(match.group()), None)
    return list(found)


FINDERS: dict[str, Callable[[str], set[str]]] = {"GA": find_ga}


class StatuteCitationFinder:
    """Finds the Corpus Statutes an Opinion cites, for the Jurisdictions with a pattern."""

    def __init__(self, corpus_citations: Iterable[tuple[str, str]]) -> None:
        self.by_jurisdiction: dict[str, set[str]] = {}
        for jurisdiction, citation in corpus_citations:
            self.by_jurisdiction.setdefault(jurisdiction, set()).add(citation)
        self.warnings = [
            f"no Statute citation pattern for {jurisdiction} yet; its "
            f"{len(citations)} Corpus Statutes are not used for rule (a)"
            for jurisdiction, citations in sorted(self.by_jurisdiction.items())
            if jurisdiction not in FINDERS
        ]
        self.active = {
            j: (FINDERS[j], citations)
            for j, citations in self.by_jurisdiction.items()
            if j in FINDERS
        }

    @property
    def statutes_used(self) -> int:
        return sum(len(citations) for _, citations in self.active.values())

    def find(self, text: str) -> set[str]:
        found: set[str] = set()
        for finder, citations in self.active.values():
            found.update(c for c in finder(text) if c in citations)
        return found
