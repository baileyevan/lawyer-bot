"""AC5-AC7: parsing title ODTs into Statute sections."""

import zipfile

import pytest

from fixtures.ga_odt import odt_bytes, section, title_9, title_44
from lawyer_bot.ingest.errors import IngestError
from lawyer_bot.ingest.georgia_parse import (
    SECTION_RE,
    ParseStats,
    parse_paragraphs,
    parse_release,
    read_paragraphs,
)


def write(tmp_path, name, paragraphs, style_offset=0):
    path = tmp_path / name
    path.write_bytes(odt_bytes(paragraphs, style_offset))
    return path


@pytest.fixture
def parsed(tmp_path):
    t44 = write(tmp_path, "gov.ga.ocga.title.44.odt", title_44())
    t09 = write(tmp_path, "gov.ga.ocga.title.09.odt", title_9(), style_offset=3)
    sections, stats = parse_release([t09, t44])
    return {s.number: s for s in sections}, stats


@pytest.mark.parametrize(
    ("line", "number"),
    [
        ("44-7-34. Heading.", "44-7-34"),
        ("10-1-393.5. Heading.", "10-1-393.5"),
        ("16-11-37.1. Heading.", "16-11-37.1"),
        ("34-6A-1. Heading.", "34-6A-1"),
    ],
)
def test_section_heading_forms(line, number):
    match = SECTION_RE.match(line)
    assert match and match.group(1) == number


def test_citation_and_heading(parsed):
    sections, _ = parsed
    record = sections["44-7-34"]
    assert record.citation == "O.C.G.A. § 44-7-34"
    assert record.heading == "Synthetic deposit return."
    assert sections["44-7-34.1"].citation == "O.C.G.A. § 44-7-34.1"
    assert sections["9-11-67.1"].citation == "O.C.G.A. § 9-11-67.1"


def test_hierarchy_with_article_and_part(parsed):
    sections, _ = parsed
    record = sections["44-7-34"]
    assert record.hierarchy == [
        "Georgia",
        "Title 44 Property",
        "Chapter 7 Landlord and Tenant",
        "Article 2 Security Deposits",
        "Part 1 Synthetic Part One",
        "§ 44-7-34",
    ]
    assert (record.title, record.chapter, record.article, record.part, record.section) == (
        "44",
        "7",
        "2",
        "1",
        "34",
    )


def test_new_chapter_resets_article(parsed):
    sections, _ = parsed
    assert sections["9-3-33"].article == "2"
    record = sections["9-11-67.1"]
    assert record.article is None
    assert record.hierarchy == [
        "Georgia",
        "Title 9 Civil Practice",
        "Chapter 11 Civil Practice Act",
        "§ 9-11-67.1",
    ]


def test_text_excludes_annotations_and_history(parsed):
    sections, _ = parsed
    record = sections["44-7-1"]
    assert record.text == (
        "(a) A synthetic landlord does a synthetic thing.\n(b) A synthetic tenant also."
    )
    for record in sections.values():
        assert "case note" not in record.text
        assert "Fake L. Rev." not in record.text
        assert "History" not in record.text
        assert "Ga. L." not in record.text


def test_history_goes_to_metadata(parsed):
    sections, _ = parsed
    assert sections["44-7-1"].history == "Ga. L. 1990, p. 1."
    assert "Ga. L." not in sections["44-7-1"].piece_text()


def test_toc_entries_are_not_sections(parsed):
    sections, stats = parsed
    assert set(sections) == {"44-1-1", "44-7-1", "44-7-34", "44-7-34.1", "9-3-33", "9-11-67.1"}


def test_annotation_sentence_is_not_a_heading(parsed):
    # "Article 3 of this chapter was made up, ..." sits in annotations and must not
    # become the Article of the sections that follow.
    sections, _ = parsed
    assert sections["44-7-1"].article == "1"


def test_repealed_and_empty_skipped_and_counted(parsed):
    sections, stats = parsed
    assert "44-7-2" not in sections
    assert "44-7-3" not in sections
    assert stats.skipped == 2


def test_duplicate_keeps_first_and_warns(parsed):
    sections, stats = parsed
    assert sections["44-7-34"].text.startswith("Synthetic deposits")
    assert stats.duplicates == 1
    assert any("O.C.G.A. § 44-7-34" in w and "duplicate" in w for w in stats.warnings)


def test_reserved_text_skipped():
    stats = ParseStats()
    paras = ["TITLE 1 X", "CHAPTER 1 Y", *section("1-1-1", "Gone.", ["Reserved."], "Ga. L. 1.")]
    assert parse_paragraphs(paras, "f.odt", stats) == []
    assert stats.skipped == 1


def test_section_without_history():
    stats = ParseStats()
    paras = ["TITLE 1 X", "CHAPTER 1 Y", *section("1-1-1", "Kept.", ["Some text."])]
    (record,) = parse_paragraphs(paras, "f.odt", stats)
    assert record.history is None
    assert record.text == "Some text."


def test_style_names_do_not_matter(tmp_path):
    a = read_paragraphs(write(tmp_path, "a.odt", title_44(), style_offset=0))
    b = read_paragraphs(write(tmp_path, "b.odt", title_44(), style_offset=5))
    assert a == b


def test_not_a_zip_fails_naming_the_file(tmp_path):
    path = tmp_path / "gov.ga.ocga.title.44.odt"
    path.write_bytes(b"this is not a zip")
    with pytest.raises(IngestError, match="gov.ga.ocga.title.44.odt"):
        read_paragraphs(path)


def test_zip_without_content_xml_fails_naming_the_file(tmp_path):
    path = tmp_path / "gov.ga.ocga.title.51.odt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/vnd.oasis.opendocument.text")
    with pytest.raises(IngestError, match=r"gov\.ga\.ocga\.title\.51\.odt.*content\.xml"):
        read_paragraphs(path)


def test_dtd_is_refused(tmp_path):
    path = tmp_path / "evil.odt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "content.xml",
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><x>&a;</x>',
        )
    with pytest.raises(IngestError, match="evil.odt"):
        read_paragraphs(path)


def test_oversized_content_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr("lawyer_bot.ingest.georgia_parse.MAX_CONTENT_BYTES", 100)
    path = write(tmp_path, "big.odt", title_44())
    with pytest.raises(IngestError, match="size limit"):
        read_paragraphs(path)
