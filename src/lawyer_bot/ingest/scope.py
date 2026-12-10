"""Practice Area scope: which Statute sections are kept in the Corpus.

The scope is a reviewable TOML file of entries. Each entry names a title (optionally
narrowed by chapter, article and part) or a single section, and the Practice Areas it
serves.
"""

import re
import tomllib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from lawyer_bot.ingest.errors import InputError
from lawyer_bot.ingest.models import StatuteSection

PRACTICE_AREAS = ("personal_injury", "landlord_tenant", "debt_consumer", "employment")
NUMBER_RE = re.compile(r"^\d+[A-Z]?$")
SECTION_NUMBER_RE = re.compile(r"^\d+[A-Z]?-\d+[A-Z]?-\d+(?:\.\d+)?$")
ENTRY_KEYS = {"title", "chapter", "article", "part", "section", "practice_areas", "note"}


@dataclass(frozen=True)
class ScopeEntry:
    title: str
    chapter: str | None = None
    article: str | None = None
    part: str | None = None
    section: str | None = None  # a full section number, e.g. "9-11-67.1"
    practice_areas: tuple[str, ...] = ()

    def describe(self) -> str:
        if self.section:
            return f"§ {self.section}"
        parts = [f"Title {self.title}"]
        for label, value in (
            ("Chapter", self.chapter),
            ("Article", self.article),
            ("Part", self.part),
        ):
            if value:
                parts.append(f"{label} {value}")
        return " ".join(parts)

    def matches(self, section: StatuteSection) -> bool:
        if self.section:
            return section.number.upper() == self.section
        return (
            section.title == self.title
            and _same(self.chapter, section.chapter)
            and _same(self.article, section.article)
            and _same(self.part, section.part)
        )


def _same(wanted: str | None, actual: str | None) -> bool:
    return wanted is None or (actual is not None and actual.upper() == wanted)


def _number(value: object, field_name: str, where: str) -> str:
    text = str(value).strip().upper() if isinstance(value, str | int) else ""
    if not NUMBER_RE.match(text):
        raise InputError(f'{where}: {field_name} must be a number such as "7" or "6A"')
    return str(int(text)) if text.isdigit() else text.lstrip("0") or "0"


def _entry(raw: object, index: int) -> ScopeEntry:
    where = f"scope entry {index}"
    if not isinstance(raw, dict):
        raise InputError(f"{where} is not a table")
    unknown = set(raw) - ENTRY_KEYS
    if unknown:
        raise InputError(f"{where}: unknown key(s) {', '.join(sorted(unknown))}")
    areas = raw.get("practice_areas")
    if (
        not isinstance(areas, list)
        or not areas
        or any(area not in PRACTICE_AREAS for area in areas)
    ):
        raise InputError(
            f"{where}: practice_areas must list one or more of {', '.join(PRACTICE_AREAS)}"
        )
    if "section" in raw:
        if set(raw) & {"title", "chapter", "article", "part"}:
            raise InputError(f"{where}: a section entry cannot also set title/chapter/article/part")
        section = str(raw["section"]).strip().upper()
        if not SECTION_NUMBER_RE.match(section):
            raise InputError(f'{where}: section must look like "9-11-67.1"')
        title, rest = section.split("-", 1)
        section = f"{int(title)}-{rest}"
        return ScopeEntry(
            title=str(int(title)),
            section=section,
            practice_areas=tuple(areas),
        )
    if "title" not in raw:
        raise InputError(f"{where}: needs a title or a section")
    return ScopeEntry(
        title=_number(raw["title"], "title", where),
        chapter=_number(raw["chapter"], "chapter", where) if "chapter" in raw else None,
        article=_number(raw["article"], "article", where) if "article" in raw else None,
        part=_number(raw["part"], "part", where) if "part" in raw else None,
        practice_areas=tuple(areas),
    )


@dataclass
class Scope:
    entries: list[ScopeEntry]

    @property
    def titles(self) -> set[str]:
        """The title numbers whose files must be downloaded."""
        return {entry.title for entry in self.entries}

    def apply(self, sections: list[StatuteSection]) -> tuple[list[StatuteSection], list[str]]:
        """Keep matching sections, tagged with their Practice Areas, and warn about entries
        that matched nothing."""
        used: set[int] = set()
        kept: list[StatuteSection] = []
        for section in sections:
            areas: set[str] = set()
            for index, entry in enumerate(self.entries):
                if entry.matches(section):
                    used.add(index)
                    areas.update(entry.practice_areas)
            if areas:
                section.practice_areas = [a for a in PRACTICE_AREAS if a in areas]
                kept.append(section)
        warnings = [
            f"scope entry {entry.describe()} matched no section in this release"
            for index, entry in enumerate(self.entries)
            if index not in used
        ]
        return kept, warnings


def parse_scope(text: str, source: str = "scope") -> Scope:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise InputError(f"{source} is not valid TOML: {exc}") from exc
    raw_entries = data.get("entry")
    if not isinstance(raw_entries, list) or not raw_entries:
        raise InputError(f"{source} has no [[entry]] tables")
    return Scope([_entry(raw, i) for i, raw in enumerate(raw_entries, start=1)])


def load_scope(path: Path | None = None) -> Scope:
    """The Georgia scope (the packaged georgia_scope.toml unless a path is given)."""
    if path is not None:
        return parse_scope(path.read_text(encoding="utf-8"), path.name)
    text = resources.files("lawyer_bot.ingest").joinpath("georgia_scope.toml").read_text("utf-8")
    return parse_scope(text, "georgia_scope.toml")
