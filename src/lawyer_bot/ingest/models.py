"""Records passed between the ingestion steps."""

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class StatuteSection:
    """One Statute section parsed from a source file, with its place in the hierarchy."""

    citation: str  # canonical, e.g. "O.C.G.A. § 44-7-34" (ADR 0002)
    number: str  # e.g. "44-7-34"
    heading: str
    text: str  # the statutory text only, no annotations (ADR 0001)
    history: str | None
    hierarchy: list[str]  # e.g. ["Georgia", "Title 44 Property", ..., "§ 44-7-34"]
    title: str
    chapter: str | None
    article: str | None
    part: str | None
    section: str
    source_file: str
    source_url: str = ""
    practice_areas: list[str] = field(default_factory=list)

    def piece_text(self) -> str:
        """The text stored in (and embedded for) the section's piece."""
        return f"{self.citation}. {self.heading}\n\n{self.text}"

    def authority_metadata(self, release: str) -> dict[str, Any]:
        return {
            "hierarchy": self.hierarchy,
            "title": self.title,
            "chapter": self.chapter,
            "article": self.article,
            "part": self.part,
            "section": self.section,
            "history": self.history,
            "release": release,
            "practice_areas": self.practice_areas,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StatuteSection":
        return cls(**data)
