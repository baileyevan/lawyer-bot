"""Milestone 11 AC10: README and docs prose is wrapped at 100 characters.

Exempt: docs/BRIEF.md and the ADRs (one paragraph per line), the generated block in
docs/eval-results.md, code blocks, table rows, headings, lines that cannot be broken
(a single long link or image) and the README status line, which tests/test_readme.py
reads as one line.
"""

import re
from pathlib import Path

import pytest

# A line that is only one Markdown link or image (after a list marker), with optional
# trailing punctuation.
ONE_LINK = re.compile(r"(?:[-*]\s+)?!?\[[^\]]*\]\([^)\s]*\)[.,;:]?")
ROOT = Path(__file__).resolve().parent.parent
MAX_LINE = 100
FILES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
FILES = [path for path in FILES if path.name != "BRIEF.md"]


def long_prose_lines(text: str) -> list[int]:
    long_lines = []
    in_code = in_generated = False
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if stripped.startswith("<!-- BEGIN GENERATED"):
            in_generated = True
        if stripped.startswith("<!-- END GENERATED"):
            in_generated = False
            continue
        if in_code or in_generated or len(line) <= MAX_LINE:
            continue
        if stripped.startswith(("|", "#")):
            continue
        if ONE_LINK.fullmatch(stripped):  # a single link or image cannot be broken
            continue
        if stripped.startswith("**Status:**"):
            continue  # tests/test_readme.py reads the README status as one line
        long_lines.append(number)
    return long_lines


@pytest.mark.parametrize("path", FILES, ids=[p.name for p in FILES])
def test_prose_lines_fit_in_100_characters(path):
    assert long_prose_lines(path.read_text(encoding="utf-8")) == []


def test_the_check_flags_long_prose_and_skips_exempt_lines():
    long = "word " * 25
    text = "\n".join(
        [
            long,
            "```",
            long,
            "```",
            "| " + long,
            "# " + long,
            "- [" + "a link " * 15 + "](docs/x.md)",
            "<!-- BEGIN GENERATED: x -->",
            long,
            "<!-- END GENERATED -->",
            "- " + long,
        ]
    )
    assert long_prose_lines(text) == [1, 11]
