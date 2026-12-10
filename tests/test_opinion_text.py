"""Milestone 3 AC10-AC12: Opinion text to paragraphs and pieces."""

from fixtures.courtlistener import inline_pre, sentences
from lawyer_bot.ingest.opinion_text import (
    group_paragraphs,
    html_paragraphs,
    opinion_paragraphs,
    piece_header,
    plain_paragraphs,
)


def test_paragraphs_from_html_blocks():
    html = (
        "<div><h2>OPINION</h2><p>First &amp; only <i>synthetic</i>\n   paragraph.</p>"
        "<blockquote><p>A quoted rule.</p></blockquote><ul><li>One item</li></ul>"
        "Loose text<script>alert(1)</script><style>p{}</style></div>"
    )
    assert html_paragraphs(html) == [
        "OPINION",
        "First & only synthetic paragraph.",
        "A quoted rule.",
        "One item",
        "Loose text",
    ]


def test_star_pagination_removed():
    html = (
        '<p>The rule <span class="star-pagination">*805</span> applies '
        "here *806 and continues; a 5*3 product and **12 marks.</p>"
        '<p>Harvard <page-number citation-index="1" label="7">*7</page-number>text.</p>'
    )
    assert html_paragraphs(html) == [
        "The rule applies here and continues; a 5*3 product and marks.",
        "Harvard text.",
    ]


def test_pre_and_plain_text_split_at_blank_lines():
    html = "<pre>First  line\ncontinues.\n\n  *12\nSecond paragraph.\n \nThird.</pre>"
    assert html_paragraphs(html) == ["First line continues.", "Second paragraph.", "Third."]
    assert plain_paragraphs("One\ntwo.\n\n\nThree &amp; four.") == ["One two.", "Three &amp; four."]


def test_first_non_empty_field_is_the_source():
    fields = {
        "html_with_citations": "  ",
        "html_columbia": "",
        "html_lawbox": "<p>From lawbox.</p>",
        "plain_text": "From plain text.",
    }
    assert opinion_paragraphs(fields) == ("html_lawbox", ["From lawbox."])
    assert opinion_paragraphs({"plain_text": "A\n\nB"}) == ("plain_text", ["A", "B"])
    assert opinion_paragraphs({}) == (None, [])


def words(texts):
    return " ".join(texts).split()


def test_grouping_keeps_whole_paragraphs_under_the_limit():
    paragraphs = [sentences(f"p{i}", 6) for i in range(10)]  # about 430 chars each
    pieces = group_paragraphs(paragraphs, 1000, 500)
    assert all(len(p.text) <= 1000 for p in pieces[:-1])
    assert [(p.paragraph_start, p.paragraph_end) for p in pieces] == [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (8, 9),
    ]
    assert pieces[0].text == paragraphs[0] + "\n\n" + paragraphs[1]
    assert "\n\n".join(p.text for p in pieces) == "\n\n".join(paragraphs)


def test_short_last_piece_is_merged():
    paragraphs = [sentences("a", 12), sentences("b", 12), "A short closing line."]
    pieces = group_paragraphs(paragraphs, 1000, 500)
    assert len(pieces) == 2
    assert pieces[-1].paragraph_end == 2
    assert pieces[-1].text.endswith("\n\nA short closing line.")


def test_oversized_paragraph_split_at_sentence_ends():
    long = sentences("long", 60)  # about 4,300 chars
    paragraphs = ["Intro paragraph that is short.", long, sentences("tail", 10)]
    pieces = group_paragraphs(paragraphs, 1000, 200)
    assert all(len(p.text) <= 1000 for p in pieces)
    assert words(p.text for p in pieces) == words(paragraphs)  # nothing lost or repeated
    split = [p for p in pieces if p.paragraph_start == p.paragraph_end == 1]
    assert len(split) >= 3
    assert all(p.text.endswith("words.") for p in split)


def test_unbreakable_text_is_cut_without_loss():
    blob = "x" * 2500
    pieces = group_paragraphs([blob], 1000, 100)
    assert [len(p.text) for p in pieces] == [1000, 1000, 500]
    assert "".join(p.text for p in pieces) == blob


def test_header():
    assert piece_header("Lee v. Amber Cab Co.", "13 Cal. 3d 804", "Cal.", 1975) == (
        "Lee v. Amber Cab Co., 13 Cal. 3d 804 (Cal. 1975)"
    )


def test_courtlistener_inline_pre_is_joined_across_citations():
    # CourtListener closes and reopens <pre class="inline"> around every linked citation.
    html = inline_pre(
        "First paragraph cites Smith v. Jones, ",
        (111, "250 Ga. 1"),
        " (1990), and Doe v. Roe, ",
        (112, "260 Ga. 2"),
        ", in one sentence.\n\nSecond paragraph.",
    )
    assert html_paragraphs(html) == [
        "First paragraph cites Smith v. Jones, 250 Ga. 1 (1990), and Doe v. Roe, 260 Ga. 2, "
        "in one sentence.",
        "Second paragraph.",
    ]


def test_pre_text_is_separate_from_neighbouring_blocks():
    html = "<p>Before.</p><pre>Inside one\nline.\n\nInside two.</pre><p>After.</p>"
    assert html_paragraphs(html) == ["Before.", "Inside one line.", "Inside two.", "After."]
