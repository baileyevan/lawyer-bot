"""Milestone 8 AC1-AC13, AC19, AC22, AC28: the README and the docs pages (all offline)."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

from lawyer_bot.evaluation.report import BEGIN_MARKER, END_MARKER

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
EVAL_RESULTS = ROOT / "docs" / "eval-results.md"
SECTIONS = [
    "Legal Information, not Legal Advice",
    "Demo",
    "Quick start",
    "Architecture",
    "How answers are grounded",
    "Evaluation results",
    "Limitations",
    "Documentation",
    "License",
]
NEW_PAGES = [
    "setup.md",
    "ingestion.md",
    "retrieval.md",
    "answering.md",
    "web.md",
    "evaluation.md",
    "eval-results.md",
    "demo.md",
    "development.md",
]
LINK = re.compile(r"!?\[([^\]]*)\]\(([^)\s]+)\)")
FENCE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)


def without_code(text: str) -> str:
    return FENCE.sub("", text)


def headings(text: str) -> list[str]:
    return [line[3:].strip() for line in without_code(text).splitlines() if line.startswith("## ")]


def section(name: str) -> str:
    text = README.replace("\r\n", "\n")
    start = text.index(f"\n## {name}\n")
    end = text.find("\n## ", start + 1)
    return text[start : end if end != -1 else len(text)]


def flat(text: str) -> str:
    """The text on one line, so wrapped phrases still match."""
    return " ".join(text.split())


def bullets(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("- ")]


# --- AC1, AC2: start and sections ---


def test_readme_starts_with_the_title_a_short_pitch_and_the_status():
    lines = README.replace("\r\n", "\n").split("\n")
    assert lines[0] == "# Lawyer Bot" and lines[1] == ""
    pitch = lines[2 : lines.index("", 2)]
    assert 1 <= len(pitch) <= 5
    status = lines[lines.index("", 2) + 1]
    assert status.startswith("**Status:**")
    assert "485 Georgia Statutes (O.C.G.A.)" in status and "As-of Date 2022-11-01" in status
    assert "California, Texas, federal law and Opinions are not loaded yet" in status


def test_readme_sections_are_present_and_in_order():
    assert headings(README) == SECTIONS


# --- AC3: Legal Information framing ---


def test_legal_information_section_sums_up_adr_0001():
    text = flat(section("Legal Information, not Legal Advice"))
    assert "(docs/adr/0001-legal-information-not-advice.md)" in text
    assert "Issue Assessment" in text and "Referral" in text and "never" in text
    lowered = README.lower()
    assert "acting as a lawyer" not in lowered and "gives legal advice" not in lowered


# --- AC4: quick start ---

QUICK_START = [
    "uv sync --extra embed",
    "cp .env.example .env",
    "docker compose up -d db",
    "uv run python -m lawyer_bot.db init",
    "uv run python -m lawyer_bot.ingest georgia all",
    "ollama pull qwen2:7b",
    "uv run --extra embed python -m lawyer_bot.web",
]


def test_quick_start_is_one_block_of_the_commands_in_order():
    text = section("Quick start")
    blocks = re.findall(r"```bash\n(.*?)```", text, re.DOTALL)
    assert len(blocks) == 1
    assert [line.strip() for line in blocks[0].splitlines() if line.strip()] == QUICK_START
    for need in ("uv", "Docker Desktop", "Ollama", "Anthropic", "2 GB", "GPU"):
        assert need in text, need
    assert "(docs/ingestion.md)" in text


def test_quick_start_explains_the_optional_anthropic_path_and_the_ingest_time():
    # Milestone 10 AC2, AC3: prose only; the one bash block stays the $0 Ollama path (R6).
    text = section("Quick start")
    (block,) = re.findall(r"```bash\n(.*?)```", text, re.DOTALL)
    assert "ANTHROPIC" not in block.upper()
    prose = flat(without_code(text))
    for need in (
        "LLM_PROVIDER=anthropic",
        "ANTHROPIC_API_KEY",
        "`.env`",
        "optional and paid",
        "Ollama is the free default",
        "sent to Anthropic's API",
        "skip `ollama pull qwen2:7b`",
        "(docs/setup.md)",
        "`ingest georgia all`",
        "several minutes",
        "not hung",
    ):
        assert need in prose, need
    assert not re.search(r"recommend\w*[^.]*anthropic", prose, re.IGNORECASE)


R_ID = re.compile(r"\bR\d+\b")


def test_every_r_id_links_the_brief_or_is_explained():
    # Milestone 10 AC4, AC5: each paragraph or bullet naming an R-ID links the Brief.
    blocks = re.split(r"\n\s*\n|\n(?=- )", without_code(README.replace("\r\n", "\n")))
    named = [block for block in blocks if R_ID.search(block)]
    assert len(named) >= 4
    for block in named:
        assert "(docs/BRIEF.md)" in block, block
    limitation = next(b for b in bullets(section("Limitations")) if "R8-R12" in b)
    assert "[Brief](docs/BRIEF.md)" in limitation
    lowered = flat(" ".join(b for b in named if "R8-R12" in b)).lower()
    for gloss in ("loading and dating the sources and opinions", "federal authorities", "gif"):
        assert gloss in lowered, gloss
    documentation = flat(section("Documentation"))
    assert "R-numbers in this README" in documentation and "requirement IDs" in documentation


def test_quick_start_modules_exist_without_loading_torch():
    modules = sorted(
        {m for line in QUICK_START for m in re.findall(r"python -m (lawyer_bot[\w.]*)", line)}
    )
    assert modules == ["lawyer_bot.db", "lawyer_bot.ingest", "lawyer_bot.web"]
    script = (
        "import importlib.util, sys\n"
        "for name in sys.argv[1:]:\n"
        "    spec = importlib.util.find_spec(name)\n"
        "    assert spec is not None, name\n"
        "    if spec.submodule_search_locations is not None:\n"
        "        assert importlib.util.find_spec(name + '.__main__') is not None, name\n"
        "print([m for m in ('torch', 'sentence_transformers') if m in sys.modules])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, *modules], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


# --- AC5, AC6: architecture ---


def test_architecture_has_one_mermaid_block_with_every_part():
    text = section("Architecture")
    blocks = re.findall(r"```mermaid\n(.*?)```", text, re.DOTALL)
    assert len(blocks) == 1 and README.count("```mermaid") == 1
    diagram = blocks[0].lower()
    for word in ("ingest", "pgvector", "retrieval", "answer", "web", "chat", "evaluation"):
        assert word in diagram, word
    for word in ("archive.org", "courtlistener", "bge-m3", "rrf", "ollama", "claude haiku"):
        assert word in diagram, word
    # Labels with (), §, + or / are quoted so that GitHub renders them.
    for label in re.findall(r"\w+\[\(?(.*?)\)?\]", blocks[0]):
        if any(ch in label for ch in "()§+/"):
            assert label.startswith('"') and label.endswith('"'), label
    assert "<img" not in README.lower()


def test_architecture_names_the_module_behind_each_box():
    text = section("Architecture")
    for module, target in (
        ("lawyer_bot.ingest", "src/lawyer_bot/ingest/"),
        ("lawyer_bot.retrieval", "src/lawyer_bot/retrieval/"),
        ("lawyer_bot.answering", "src/lawyer_bot/answering/"),
        ("lawyer_bot.web", "src/lawyer_bot/web/"),
        ("lawyer_bot.chat", "src/lawyer_bot/chat.py"),
        ("lawyer_bot.evaluation", "src/lawyer_bot/evaluation/"),
    ):
        assert f"[`{module}`]({target})" in text, module


# --- AC7: grounding ---


def test_grounding_section_explains_cite_or_decline_briefly():
    text = section("How answers are grounded")
    assert len(bullets(text)) <= 10
    lowered = flat(text).lower()
    for phrase in (
        "json",
        "source id",
        "written by code",
        "as-of date",
        "referral",
        "disclaimer",
        "number",
        "words",
        "link or html",
        "verdict",
        "declines",
    ):
        assert phrase in lowered, phrase
    assert "(docs/answering.md)" in text and "Where this falls short" in text


# --- AC8, AC19: evaluation results ---


def generated_block() -> str:
    text = EVAL_RESULTS.read_text(encoding="utf-8")
    return text[text.index(BEGIN_MARKER) : text.index(END_MARKER)]


def test_evaluation_section_is_dated_scoped_and_linked():
    text = flat(section("Evaluation results"))
    for needed in (
        "2026-12-11",
        "`BAAI/bge-m3`",
        "19 of 60 in-scope questions",
        "only Georgia Statutes are loaded",
        "| hit@1 | hit@5 | hit@10 | recall@10 | MRR |",
        "Milestone 6, 2026-12-10, Ollama `qwen2:7b`, GA questions only",
        "not rerun in this milestone",
        "| expected_cited | 0.684 (13/19) |",
        "| decline_accuracy | 1.000 (2/2) |",
        "| false_decline_rate | 0.100 (2/20) |",
        "| intake_accuracy | 1.000 (16/16) |",
        "| no_verdict_rate | 1.000 (22/22) |",
        "(docs/eval-results.md)",
        "(docs/evaluation.md)",
    ):
        assert needed in text, needed
    assert "small" in text and "lexical" in text


def test_readme_retrieval_numbers_match_the_generated_block():
    text = section("Evaluation results")
    row = next(line for line in text.splitlines() if line.startswith("| 19 of 60"))
    numbers = re.findall(r"\d\.\d{3}", row)
    assert len(numbers) == 5
    block = generated_block()
    overall = next(line for line in block.splitlines() if line.startswith("| overall |"))
    assert "| 19 / 60 |" in overall
    assert re.findall(r"\d\.\d{3}", overall) == numbers
    run_date = re.search(r"- Run date: (\d{4}-\d{2}-\d{2}) \(UTC\)", block).group(1)
    assert run_date in text
    assert "- Embedding model: `BAAI/bge-m3`" in block
    assert "| GA | statute | 485 | 2022-11-01 |" in block  # the status line's count
    assert "- Answering model: not run in this refresh" in block


def test_eval_results_has_one_marker_pair_and_the_milestone_6_section_outside():
    text = EVAL_RESULTS.read_text(encoding="utf-8")
    assert text.count(BEGIN_MARKER) == 1 and text.count(END_MARKER) == 1
    begin, end = text.index(BEGIN_MARKER), text.index(END_MARKER)
    assert begin < end
    intro, outside = text[:begin], text[end:]
    assert "uv run --extra embed python -m lawyer_bot.evaluation run --publish" in intro
    heading = "## Answer metrics: last recorded run (Milestone 6)"
    assert heading in outside and heading not in text[begin:end]
    for needed in (
        "2026-12-10",
        "`qwen2:7b`",
        "GA questions only",
        "`5878050`",
        "no `results.json`",
        "--answers --publish",
        "| expected_cited | 0.684 (13/19) |",
        "| no_verdict_rate | 1.000 (22/22) |",
    ):
        assert needed in outside, needed


def test_eval_results_holds_aggregates_only():
    block = generated_block()
    assert "Small sample; only Authorities in the Corpus can be found" in block
    assert not re.search(r"[A-Z]{2}-[A-Z]{2}-\d\d", block)  # no question ids
    assert "?" not in block  # no question text
    assert ":\\" not in block and "/Users/" not in block and "postgresql" not in block


# --- AC9: limitations ---


def test_limitations_list_the_known_gaps():
    text = section("Limitations")
    lowered = flat(text).lower()
    for phrase in (
        "georgia statutes only",
        "2022-11",
        "lexical",
        "inapplicable authority",
        "routing",
        "keyword-based",
        "heuristic, not a citator",
        "needs_review",
        "7b",
        "no authentication",
        "local use only",
        "not a substitute for a lawyer",
    ):
        assert phrase in lowered, phrase
    assert len(bullets(text)) >= 8


# --- AC10, AC28: documentation and licence ---


def test_documentation_links_the_brief_glossary_adrs_and_every_page():
    text = section("Documentation")
    assert "(docs/BRIEF.md)" in text and "(GLOSSARY.md)" in text
    adrs = sorted((ROOT / "docs" / "adr").glob("*.md"))
    assert adrs
    for adr in adrs:
        title = adr.read_text(encoding="utf-8").splitlines()[0].lstrip("# ").strip()
        assert f"(docs/adr/{adr.name})" in text, adr.name
        assert title.lower() in text.lower(), title
    for page in NEW_PAGES:
        assert (ROOT / "docs" / page).is_file(), page
        assert f"(docs/{page})" in text, page


def test_license_section_states_the_licence_status_data_and_disclaimer():
    text = flat(section("License"))
    assert "has not been chosen yet" in text and "all rights reserved" in text
    assert "Georgia v. Public.Resource.Org" in text and "public domain" in text
    assert "Free Law Project" in text and "none of it is committed" in text
    assert "Legal Information, not Legal Advice" in text
    if (ROOT / "LICENSE").exists():
        assert "(LICENSE)" in text


# --- AC22: demo ---


def test_demo_section_links_the_recipe_and_never_a_missing_image():
    text = section("Demo")
    assert "(docs/demo.md)" in text
    gif = ROOT / "docs" / "demo.gif"
    if gif.exists():
        assert re.search(r"!\[[^\]\s][^\]]*\]\(docs/demo\.gif\)", README)
    else:
        assert "pending human task" in text
        assert "demo.gif" not in README
    for image in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", README):
        assert (ROOT / image).is_file(), image


def test_demo_recipe_covers_the_recording_steps():
    recipe = (ROOT / "docs" / "demo.md").read_text(encoding="utf-8")
    for needed in (
        "ollama pull qwen2.5:7b",
        "LLM_PROVIDER=anthropic",
        "python -m lawyer_bot.web",
        "What is Georgia's deadline to return a security deposit?",
        "Issue Assessment",
        "traffic ticket",
        "ScreenToGif",
        "800 px",
        "15-30 seconds",
        "5 MB",
        "account numbers",
        "`.env`",
        "terminal history",
        "unedited",
        "docs/demo.gif",
        "![",
        "one message",
        "**Skip the follow-up questions**",
    ):
        assert needed in recipe, needed
    assert "Do not type questions that ask for a verdict" in recipe  # ADR 0001
    # The recipe's tip matches the real button label and the Intake prompt (Milestone 10 AC6).
    page = (ROOT / "src" / "lawyer_bot" / "web" / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    assert ">Skip the follow-up questions</button>" in page
    intake = (ROOT / "src" / "lawyer_bot" / "answering" / "intake.py").read_text(encoding="utf-8")
    assert "Answer them in one message, or skip the follow-up questions" in intake


# --- AC11, AC13: moved docs and links ---


@pytest.mark.parametrize(
    ("page", "phrases"),
    [
        ("setup.md", ["# Getting started", "## Answering model", "OLLAMA_NUM_CTX"]),
        ("ingestion.md", ["## Ingesting Georgia Statutes", "## Ingesting Opinions", "63 GB"]),
        ("retrieval.md", ["# Searching the Corpus", "Jurisdiction filter (R15)"]),
        ("answering.md", ["# Asking questions", "Where this falls short", "Cite or decline"]),
        ("web.md", ["# Web chat", "Threat-model limits"]),
        ("evaluation.md", ["# Evaluating retrieval", "## Publishing results", "Review step"]),
        ("development.md", ["# Checks", "uv run pytest -m db", "test_eval_publish.py"]),
    ],
)
def test_detailed_sections_moved_to_docs(page, phrases):
    text = (ROOT / "docs" / page).read_text(encoding="utf-8")
    for phrase in phrases:
        assert phrase in text, phrase


def markdown_files() -> list[Path]:
    files = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
    return [path for path in files if ".factory" not in path.relative_to(ROOT).parts]


def test_every_relative_link_resolves():
    checked = 0
    for path in markdown_files():
        text = without_code(path.read_text(encoding="utf-8"))
        for _, target in LINK.findall(text):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target = target.split("#", 1)[0]
            resolved = (path.parent / target).resolve()
            assert resolved.exists(), f"{path.relative_to(ROOT)}: {target}"
            assert ROOT in resolved.parents or resolved == ROOT, target
            checked += 1
    assert checked > 20
