"""The summary every ingest command prints at the end: one line per count."""

from dataclasses import dataclass, field


@dataclass
class Summary:
    """Counts printed at the end of a command, one per line."""

    lines: list[tuple[str, object]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add(self, label: str, value: object) -> None:
        self.lines.append((label, value))
