"""AC8, AC9: Practice Area scope."""

import pytest

from lawyer_bot.ingest.errors import InputError
from lawyer_bot.ingest.models import StatuteSection
from lawyer_bot.ingest.scope import load_scope, parse_scope


def record(number, chapter=None, article=None, part=None):
    title, middle, sec = number.split("-", 2)
    return StatuteSection(
        citation=f"O.C.G.A. § {number}",
        number=number,
        heading="Synthetic.",
        text="Synthetic text.",
        history=None,
        hierarchy=["Georgia", f"§ {number}"],
        title=title,
        chapter=chapter if chapter is not None else middle,
        article=article,
        part=part,
        section=sec,
        source_file="x.odt",
    )


@pytest.mark.parametrize(
    "section",
    [
        record("44-7-34", article="2"),
        record("9-3-33", article="2"),
        record("51-11-7"),
        record("34-7-1"),
        record("10-1-393", article="15", part="2"),
    ],
)
def test_required_sections_in_scope(section):
    kept, _ = load_scope().apply([section])
    assert kept == [section]
    assert section.practice_areas


def test_out_of_scope_sections_dropped():
    sections = [
        record("44-1-1"),  # wrong chapter
        record("10-1-1", article="1"),  # wrong article
        record("40-6-1", article="1"),
        record("11-9-501", chapter=None, article="9", part="5"),  # wrong part
        record("16-5-1"),  # a title not in scope
    ]
    kept, _ = load_scope().apply(sections)
    assert kept == []


def test_matching_levels():
    scope = load_scope()
    in_scope = [
        record("11-9-609", chapter=None, article="9", part="6"),
        record("40-6-273", article="11"),
        record("34-6A-4", chapter="6A"),
        record("9-11-67.1"),
        record("45-1-4"),
    ]
    kept, _ = scope.apply(in_scope)
    assert kept == in_scope
    kept, _ = scope.apply([record("9-11-67"), record("45-1-5")])
    assert kept == []


def test_union_of_practice_areas():
    scope = parse_scope(
        """
        [[entry]]
        title = "9"
        chapter = "3"
        practice_areas = ["personal_injury"]

        [[entry]]
        section = "9-3-24"
        practice_areas = ["debt_consumer", "personal_injury"]
        """
    )
    kept, _ = scope.apply([record("9-3-24"), record("9-3-33")])
    assert kept[0].practice_areas == ["personal_injury", "debt_consumer"]
    assert kept[1].practice_areas == ["personal_injury"]


def test_warning_for_entry_with_no_match():
    scope = parse_scope(
        """
        [[entry]]
        title = "44"
        chapter = "7"
        practice_areas = ["landlord_tenant"]

        [[entry]]
        title = "40"
        chapter = "6"
        article = "11"
        practice_areas = ["personal_injury"]
        """
    )
    kept, warnings = scope.apply([record("44-7-34")])
    assert len(kept) == 1
    assert warnings == [
        "scope entry Title 40 Chapter 6 Article 11 matched no section in this release"
    ]


def test_titles_derived_from_scope():
    assert load_scope().titles == {"9", "10", "11", "18", "33", "34", "40", "44", "45", "51"}
    scope = parse_scope('[[entry]]\nsection = "09-3-24"\npractice_areas = ["employment"]\n')
    assert scope.titles == {"9"}


@pytest.mark.parametrize(
    "toml",
    [
        "",
        '[[entry]]\ntitle = "9"\n',
        '[[entry]]\ntitle = "9"\npractice_areas = ["tax"]\n',
        '[[entry]]\ntitle = "nine"\npractice_areas = ["employment"]\n',
        '[[entry]]\nsection = "9-3"\npractice_areas = ["employment"]\n',
        '[[entry]]\nsection = "9-3-24"\ntitle = "9"\npractice_areas = ["employment"]\n',
        '[[entry]]\ntitle = "9"\nchaptr = "3"\npractice_areas = ["employment"]\n',
        "not toml [",
    ],
)
def test_invalid_scope_rejected(toml):
    with pytest.raises(InputError):
        parse_scope(toml)
