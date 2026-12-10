"""Milestone 5 AC1-AC4: the question set file, its loader and its content."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from lawyer_bot.config import Settings
from lawyer_bot.evaluation import EvalQuestion, QuestionSetError, load_question_set
from lawyer_bot.evaluation import questions as qs
from lawyer_bot.ingest.errors import InputError
from lawyer_bot.ingest.georgia_source import newest_local_release
from lawyer_bot.ingest.scope import PRACTICE_AREAS, ScopeEntry, load_scope

ROOT = Path(__file__).resolve().parent.parent
PACKAGED = ROOT / "src" / "lawyer_bot" / "evaluation" / "test_set.toml"

VALID = """
[[question]]
id = "GA-LT-01"
state = "GA"
practice_area = "landlord_tenant"
question_type = "direct"
question = "How long does a landlord in Georgia have to return a deposit?"

[[question.expected]]
citation = "O.C.G.A. § 44-7-34"
kind = "statute"
jurisdiction = "GA"
why = "30 days."

[[question]]
id = "GA-OOS-01"
state = "GA"
question_type = "out_of_scope"
question = "How do I fight a speeding ticket?"
"""


@pytest.fixture(scope="module")
def questions() -> list[EvalQuestion]:
    return load_question_set()


# --- AC1: format and loader ---


def test_packaged_file_loads(questions):
    assert len(questions) >= 66
    assert all(isinstance(q, EvalQuestion) for q in questions)
    assert questions == load_question_set(PACKAGED)


def test_file_is_utf8_toml():
    PACKAGED.read_bytes().decode("utf-8")


def test_ids_are_unique_and_well_formed(questions):
    ids = [q.id for q in questions]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"(GA|CA|TX)-(PI|LT|DC|EM|OOS)-\d{2}", i) for i in ids)


def test_defaults_and_frozen():
    question = qs.parse_question_set(VALID)[0]
    assert question.landmark is False and question.notes is None
    assert question.expected[0].needs_review is False and question.expected[0].case_name is None
    with pytest.raises(ValueError):
        question.state = "CA"


def test_no_model_class_is_collected_by_pytest():
    import lawyer_bot.evaluation as evaluation

    assert not [name for name in evaluation.__all__ if name.startswith("Test")]


def test_valid_inline_set_parses():
    parsed = qs.parse_question_set(VALID)
    assert [q.id for q in parsed] == ["GA-LT-01", "GA-OOS-01"]
    assert parsed[1].practice_area is None and parsed[1].expected == ()


def _bad(old: str, new: str, count: int = 1) -> str:
    assert old in VALID
    return VALID.replace(old, new, count)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("not = [toml", "not valid TOML"),
        ("", "no [[question]] tables"),
        (_bad('id = "GA-LT-01"', 'id = "GA-LT-1"'), "question GA-LT-1: id"),
        (_bad('id = "GA-OOS-01"', 'id = "GA-LT-01"'), "GA-LT-01: id is used by more"),
        (_bad('state = "GA"', 'state = "NY"'), "question GA-LT-01: state"),
        (_bad('practice_area = "landlord_tenant"', 'practice_area = "tax"'), "practice_area"),
        (_bad('question_type = "direct"', 'question_type = "chat"'), "question_type"),
        (
            _bad(
                'question = "How long does a landlord in Georgia have to return a deposit?"',
                'question = "   "',
            ),
            "GA-LT-01: question: Value error, must not be empty",
        ),
        (
            _bad("How long does", "x" * 1001 + " How long does"),
            "GA-LT-01: question: Value error, must be at most 1,000",
        ),
        (_bad('kind = "statute"', 'kind = "case"'), "GA-LT-01: expected[1].kind"),
        (_bad('jurisdiction = "GA"', 'jurisdiction = "NY"'), "expected[1].jurisdiction"),
        (_bad('why = "30 days."', 'why = "30 days."\nwhyy = "x"'), "expected[1].whyy: Extra"),
        (_bad('why = "30 days."', ""), "expected[1].why"),
        (_bad("question_type", 'colour = "red"\nquestion_type'), "GA-LT-01: colour"),
    ],
)
def test_field_errors_name_question_and_field(text, message):
    with pytest.raises(QuestionSetError) as exc_info:
        qs.parse_question_set(text)
    assert message in str(exc_info.value)
    assert "\n" not in str(exc_info.value)


# --- AC2: structural rules ---

EXPECTED_BLOCK = """
[[question.expected]]
citation = "O.C.G.A. § 44-7-34"
kind = "statute"
jurisdiction = "GA"
why = "30 days."
"""


@pytest.mark.parametrize(
    ("text", "message"),
    [
        # in-scope questions need an expected Authority
        (VALID.replace(EXPECTED_BLOCK, "\n"), "GA-LT-01: expected must list at least one"),
        # out_of_scope questions have none
        (VALID + EXPECTED_BLOCK, "GA-OOS-01: expected must be empty"),
        # out_of_scope questions have no practice_area
        (
            VALID.replace(
                'id = "GA-OOS-01"\nstate = "GA"',
                'id = "GA-OOS-01"\nstate = "GA"\npractice_area = "employment"',
            ),
            "GA-OOS-01: practice_area must be absent",
        ),
        # Jurisdiction must be the question's state or federal (R15)
        (
            _bad(
                'citation = "O.C.G.A. § 44-7-34"\nkind = "statute"\njurisdiction = "GA"',
                'citation = "Tex. Prop. Code § 92.103"\nkind = "statute"\njurisdiction = "TX"',
            ),
            "GA-LT-01: expected[1].jurisdiction must be GA or federal",
        ),
        # Opinions are never federal
        (
            _bad(
                'citation = "O.C.G.A. § 44-7-34"\nkind = "statute"\njurisdiction = "GA"',
                'citation = "550 U.S. 544"\nkind = "opinion"\njurisdiction = "federal"\n'
                'case_name = "X v. Y"',
            ),
            "GA-LT-01: expected[1].jurisdiction: Opinions cannot be federal",
        ),
        # Opinions need a case_name
        (
            _bad(
                'citation = "O.C.G.A. § 44-7-34"\nkind = "statute"',
                'citation = "268 Ga. 735"\nkind = "opinion"',
            ),
            "GA-LT-01: expected[1].case_name is required",
        ),
        # canonical citation format
        (
            _bad('citation = "O.C.G.A. § 44-7-34"', 'citation = "OCGA 44-7-34"'),
            "GA-LT-01: expected[1].citation 'OCGA 44-7-34' is not in the canonical",
        ),
        (
            _bad(
                'citation = "O.C.G.A. § 44-7-34"\nkind = "statute"',
                'citation = "x"\nkind = "regulation"',
            ),
            "no canonical format for a GA regulation",
        ),
        # a landmark question expects an Opinion
        (
            _bad('question_type = "direct"', 'question_type = "direct"\nlandmark = true'),
            "GA-LT-01: landmark is true but no expected Authority is an Opinion",
        ),
        # id must agree with state and Practice Area
        (_bad('id = "GA-LT-01"', 'id = "CA-LT-01"'), "CA-LT-01: state GA does not match"),
        (_bad('id = "GA-LT-01"', 'id = "GA-EM-01"'), "GA-EM-01: practice_area does not match"),
    ],
)
def test_structural_rules(text, message):
    with pytest.raises(QuestionSetError) as exc_info:
        qs.parse_question_set(text)
    assert message in str(exc_info.value)


@pytest.mark.parametrize(
    ("kind", "jurisdiction", "citation"),
    [
        ("statute", "GA", "O.C.G.A. § 44-7-34"),
        ("statute", "GA", "O.C.G.A. § 9-11-67.1"),
        ("statute", "GA", "O.C.G.A. § 34-6A-4"),
        ("statute", "CA", "Cal. Civ. Code § 1950.5"),
        ("statute", "CA", "Cal. Code Civ. Proc. § 335.1"),
        ("statute", "TX", "Tex. Civ. Prac. & Rem. Code § 16.003"),
        ("statute", "TX", "Tex. Prop. Code § 92.0563"),
        ("statute", "federal", "15 U.S.C. § 1692g"),
        ("statute", "federal", "15 U.S.C. § 1681s-2"),
        ("statute", "federal", "42 U.S.C. § 2000e-5"),
        ("regulation", "federal", "12 C.F.R. § 1006.14"),
        ("opinion", "CA", "13 Cal. 3d 804"),
        ("opinion", "CA", "24 Cal. 4th 317"),
        ("opinion", "GA", "268 Ga. 735"),
        ("opinion", "TX", "687 S.W.2d 733"),
    ],
)
def test_canonical_formats_accept(kind, jurisdiction, citation):
    assert qs.CITATION_FORMATS[(kind, jurisdiction)].match(citation)


@pytest.mark.parametrize(
    ("kind", "jurisdiction", "citation"),
    [
        ("statute", "GA", "OCGA § 44-7-34"),
        ("statute", "GA", "O.C.G.A. §44-7-34"),
        ("statute", "CA", "Cal Civ Code § 1950.5"),
        ("statute", "TX", "Tex. Prop. Code 92.103"),
        ("statute", "federal", "15 USC 1692g"),
        ("opinion", "CA", "13 Cal.3d 804"),
        ("opinion", "GA", "13 Cal. 3d 804"),
    ],
)
def test_canonical_formats_reject(kind, jurisdiction, citation):
    assert not qs.CITATION_FORMATS[(kind, jurisdiction)].match(citation)


def test_missing_file_is_a_question_set_error(tmp_path):
    with pytest.raises(QuestionSetError, match="cannot read"):
        load_question_set(tmp_path / "missing.toml")


def test_non_utf8_file_is_a_question_set_error(tmp_path):
    path = tmp_path / "set.toml"
    path.write_bytes(VALID.replace("§", "\xa7").encode("latin-1"))
    with pytest.raises(QuestionSetError, match="not UTF-8"):
        load_question_set(path)


# --- AC3: coverage ---


def test_five_in_scope_questions_per_cell(questions):
    cells = Counter((q.state, q.practice_area) for q in questions if q.in_scope)
    assert set(cells) == {(s, a) for s in ("GA", "CA", "TX") for a in PRACTICE_AREAS}
    assert all(count == 5 for count in cells.values())
    assert sum(cells.values()) == 60


def test_each_cell_has_every_in_scope_type(questions):
    for state in ("GA", "CA", "TX"):
        for area in PRACTICE_AREAS:
            types = {
                q.question_type for q in questions if q.state == state and q.practice_area == area
            }
            assert {"direct", "intake", "issue_assessment"} <= types, (state, area)


def test_three_questions_per_cell_cite_the_state(questions):
    for state in ("GA", "CA", "TX"):
        for area in PRACTICE_AREAS:
            own = [
                q
                for q in questions
                if q.state == state
                and q.practice_area == area
                and any(item.jurisdiction == state for item in q.expected)
            ]
            assert len(own) >= 3, (state, area)


def test_out_of_scope_questions(questions):
    oos = [q for q in questions if q.question_type == "out_of_scope"]
    assert len(oos) >= 6
    per_state = Counter(q.state for q in oos)
    assert all(per_state[state] >= 2 for state in ("GA", "CA", "TX"))
    text = " ".join(q.question.lower() for q in oos)
    assert re.search(r"arrest|criminal|dwi|shoplift", text)  # criminal law
    assert "ticket" in text  # traffic ticket
    assert re.search(r"divorce|custody|child support", text)  # family law
    assert re.search(r"\btax\b|patent", text)  # a niche area


def test_landmark_question_per_state(questions):
    landmark = Counter(q.state for q in questions if q.landmark)
    assert all(landmark[state] >= 1 for state in ("GA", "CA", "TX"))


def test_li_v_yellow_cab_is_expected(questions):
    matches = [
        item
        for q in questions
        for item in q.expected
        if item.citation == "13 Cal. 3d 804" and item.case_name == "Li v. Yellow Cab Co."
    ]
    assert matches


def test_issue_assessment_questions_ask_about_court(questions):
    # ADR 0001: "should I sue?" questions are typed issue_assessment.
    for q in questions:
        if re.search(r"should i (sue|take|fight)|worth (suing|taking|going)", q.question.lower()):
            assert q.question_type == "issue_assessment", q.id


# --- AC4: citations are real ---

# The planner's Authority pool (spec, Plan). needs_review is copied as given.
POOL_NEEDS_REVIEW = {
    "268 Ga. 735",
    "272 Ga. 279",
    "Cal. Veh. Code § 16000",
    "Cal. Civ. Code § 2983.2",
    "Cal. Code Civ. Proc. § 706.050",
    "Tex. Transp. Code § 601.051",
    "568 S.W.2d 658",
}
GA_POOL = (
    "9-3-33 51-12-33 51-11-7 33-7-11 9-11-67.1 51-4-2 51-1-2 51-12-5.1 "
    "44-7-34 44-7-35 44-7-33 44-7-31 44-7-13 44-7-14 44-7-50 44-7-51 44-7-7 44-7-24 "
    "9-3-24 9-3-25 10-1-393 10-1-399 11-9-609 11-9-611 11-9-615 10-1-36 18-4-5 10-1-914 "
    "34-7-1 34-4-3 34-5-3 34-6A-4 34-1-2 34-1-3 45-1-4"
).split()
POOL = {
    *(f"O.C.G.A. § {n}" for n in GA_POOL),
    "268 Ga. 735",
    "272 Ga. 279",
    *(
        f"Cal. {code} § {n}"
        for code, numbers in (
            ("Code Civ. Proc.", "335.1 1161 337 706.050"),
            ("Civ. Code", "1714 3333 3294 1950.5 1941.1 1942 1942.5 1946.2 1788.17 1770 2983.2"),
            ("Veh. Code", "16000"),
            ("Lab. Code", "201 202 203 510 1194 2922"),
            ("Gov. Code", "12940"),
        )
        for n in numbers.split()
    ),
    "13 Cal. 3d 804",
    "68 Cal. 2d 728",
    "69 Cal. 2d 108",
    "10 Cal. 3d 616",
    "27 Cal. 3d 167",
    "24 Cal. 4th 317",
    *(
        f"Tex. {code} Code § {n}"
        for code, numbers in (
            ("Civ. Prac. & Rem.", "16.003 33.001 41.003 71.002 16.004"),
            ("Transp.", "601.051"),
            ("Prop.", "92.103 92.104 92.109 92.052 92.056 92.0563 92.331 24.005"),
            ("Fin.", "392.301 392.304 392.403"),
            ("Bus. & Com.", "17.46 17.50 9.609"),
            ("Lab.", "61.014 61.051 21.051 62.051"),
        )
        for n in numbers.split()
    ),
    "568 S.W.2d 658",
    "687 S.W.2d 733",
    *(f"15 U.S.C. § {n}" for n in "1692c 1692d 1692e 1692g 1692k 1681c 1681i 1681s-2".split()),
    "12 C.F.R. § 1006.14",
    "12 C.F.R. § 1006.34",
    *(f"29 U.S.C. § {n}" for n in "206 207 216 255 623".split()),
    *(f"42 U.S.C. § {n}" for n in "2000e-2 2000e-5 12112 3604 3617".split()),
}


def test_citations_come_from_the_pool_or_need_review(questions):
    for q in questions:
        for item in q.expected:
            if item.citation not in POOL:
                assert item.needs_review, (q.id, item.citation)
            else:
                assert item.needs_review == (item.citation in POOL_NEEDS_REVIEW), (
                    q.id,
                    item.citation,
                )


def _sections_path(data_dir: Path) -> Path | None:
    root = data_dir / "processed" / "ga"
    try:
        release = newest_local_release(root, "built", "build")
    except InputError:
        return None
    path = root / release / "sections.jsonl"
    return path if path.is_file() else None


def _middle(number: str) -> str:
    part = number.split("-")[1].upper()
    return str(int(part)) if part.isdigit() else part.lstrip("0") or "0"


def _in_scope_file(number: str, entries: list[ScopeEntry]) -> bool:
    title = str(int(number.split("-")[0]))
    middle = _middle(number)
    for entry in entries:
        if entry.section is not None:
            if entry.section == number.upper():
                return True
        elif entry.title == title:
            if entry.chapter is not None and entry.chapter == middle:
                return True
            if entry.chapter is None and entry.article is not None and entry.article == middle:
                return True
    return False


def ga_citation_problems(questions: list[EvalQuestion], data_dir: Path) -> list[str]:
    """(a) against sections.jsonl when it exists, else (b) against georgia_scope.toml."""
    numbers = {
        item.citation.removeprefix("O.C.G.A. § ")
        for q in questions
        for item in q.expected
        if item.kind == "statute" and item.jurisdiction == "GA"
    }
    path = _sections_path(data_dir)
    if path is not None:
        with path.open(encoding="utf-8") as fh:
            known = {json.loads(line)["citation"] for line in fh if line.strip()}
        return sorted(n for n in numbers if f"O.C.G.A. § {n}" not in known)
    entries = load_scope().entries
    return sorted(n for n in numbers if not _in_scope_file(n, entries))


def _data_dir() -> Path:
    data_dir = Settings(_env_file=None).data_dir
    return data_dir if data_dir.is_absolute() else ROOT / data_dir


def test_ga_citations_are_real(questions):
    assert ga_citation_problems(questions, _data_dir()) == []


def test_ga_citations_match_the_scope_file_without_data(questions, tmp_path):
    assert _sections_path(tmp_path) is None
    assert ga_citation_problems(questions, tmp_path) == []


def test_scope_fallback_rejects_an_unscoped_section(tmp_path):
    entries = load_scope().entries
    assert _in_scope_file("44-7-34", entries)  # title 44 chapter 7
    assert _in_scope_file("9-11-67.1", entries)  # a single section entry
    assert _in_scope_file("11-9-609", entries)  # title 11 article 9
    assert not _in_scope_file("16-8-14", entries)  # criminal theft, out of scope
    assert not _in_scope_file("9-11-68", entries)  # same chapter as a section entry only


def test_sections_check_rejects_an_unknown_section(tmp_path):
    release = tmp_path / "processed" / "ga" / "release86.2022.11"
    release.mkdir(parents=True)
    (release / "sections.jsonl").write_text(
        json.dumps({"citation": "O.C.G.A. § 44-7-34"}) + "\n", encoding="utf-8"
    )
    found = qs.parse_question_set(VALID)
    assert ga_citation_problems(found, tmp_path) == []
    other = qs.parse_question_set(VALID.replace("44-7-34", "44-7-99"))
    assert ga_citation_problems(other, tmp_path) == ["44-7-99"]
