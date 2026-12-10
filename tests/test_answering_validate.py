"""Milestone 7 AC30: the link and markup filter on model text (NFKC, broader patterns)."""

import pytest

from fixtures.answering import (
    DEPOSIT_POINT,
    DEPOSIT_URL,
    GA,
    direct_reply,
    make_answerer,
    point,
)
from lawyer_bot.answering.validate import has_link_or_markup

QUESTION = "How long does a landlord in Georgia have to return a security deposit?"


@pytest.mark.parametrize(
    "text",
    [
        "See ｈｔｔｐｓ：//evil.example now.",
        "See ｗｗｗ．evil．com now.",
        "Write to mailto:help@evil.example today.",
        "Open data:text/html;base64,PHNjcmlwdD4= now.",
        "Open data:,hello now.",
        "Read file:///etc/passwd now.",
        "Run vbscript:msgbox now.",
        "Go to //evil.example/x now.",
        "Visit evil.com for help.",
        "Visit lawhelp.org.",
        "Visit some-site.net today.",
        "Visit ga.gov now.",
        "Visit school.edu now.",
        "Visit ga.us now.",
        "Visit tool.io now.",
        "Visit help.info now.",
        "Visit find.law now.",
        "Visit EVIL.COM now.",
        "Visit evil.com.au now.",
        "See evil.com's page now.",
        "Visit evil.gov. Then pay.",
        "Ｃｌｉｃｋ <ｂ>here</ｂ> now.",
        "See https://evil.example now.",
        "Click javascript:alert(1) now.",
    ],
)
def test_links_in_any_form_are_found(text):
    assert has_link_or_markup(text)


@pytest.mark.parametrize(
    "text",
    [
        "Under O.C.G.A. § 44-7-34 the landlord must return the deposit.",
        "Li v. Yellow Cab Co., 13 Cal. 3d 804, adopted comparative negligence.",
        "The U.S. Code and 42 U.S.C. § 1983 allow a claim.",
        "Cal. Gov. Code § 12940 bars discrimination.",
        "Cal.Gov.Code § 12940 bars discrimination.",
        "Cal.Gov. Code § 12940 bars discrimination.",
        "Tex.Gov't Code § 552.001 covers public information.",
        "Tex.Gov\u2019t Code § 552.001 covers public information.",
        "Tex. Gov't Code § 552.001 covers public information.",
        "Ga.Gov. Code is not a code; the point is the dot.",
        "Tex. Prop. Code § 92.103 sets the deadline.",
        "The tenant may keep personal data: a list of damages is required.",
        "The landlord must file: a written notice comes first.",
        "A sum < 5 is small, and/or larger sums.",
        "687 S.W.2d 733 is an Opinion.",
        "The deposit is 1.5 times the rent.",
    ],
)
def test_real_citations_and_prose_are_kept(text):
    assert not has_link_or_markup(text)


@pytest.mark.parametrize(
    "extra",
    ["See ｈｔｔｐｓ：//evil.example now.", "See ｗｗｗ．evil．com now.", "Visit evil.com now."],
)
def test_points_with_disguised_links_are_dropped(extra):
    reply = direct_reply(point(f"{DEPOSIT_POINT} {extra}", "S1"), point(DEPOSIT_POINT, "S1"))
    answerer, _, _ = make_answerer(reply)
    answer = answerer.answer(QUESTION, GA)
    assert answer.dropped_points == 1
    assert "evil" not in answer.text
    assert [c.source_url for c in answer.citations] == [DEPOSIT_URL]
