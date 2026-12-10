"""Milestone 3 AC18: overrule statements found in html_with_citations."""

from fixtures.courtlistener import inline_pre
from lawyer_bot.ingest.opinion_text import overrule_statements, split_sentences

OWN = 900


def cite(cluster_id, text):
    return (
        f'<span class="citation" data-id="{cluster_id}"><a href="/opinion/{cluster_id}/'
        f'synthetic-slug/" aria-description="Citation for case">{text}</a></span>'
    )


def found(html):
    return [(s.target_cluster_id, s.form, s.scope) for s in overrule_statements(html, OWN)]


def test_active_form_targets_citations_after_the_verb():
    html = (
        f"<p>Following {cite(1, '10 Ga. 1')}, we hereby overrule Pine v. Oak, "
        f"{cite(2, '20 Ga. 2')}, and Elm v. Ash, {cite(3, '30 Ga. App. 3')}. Next.</p>"
    )
    assert found(html) == [(2, "active", "full"), (3, "active", "full")]


def test_passive_form_marks_only_the_overruled_opinion():
    html = (
        f"<p>See Pine v. Oak, {cite(2, '20 Ga. 2')} (1990), overruled by Elm v. Ash, "
        f"{cite(3, '30 Ga. 3')} (2001). Also Fir v. Yew, {cite(4, '40 Ga. 4')}, was "
        f"disapproved in {cite(5, '50 Ga. 5')}.</p>"
    )
    assert found(html) == [(2, "passive", "full"), (4, "passive", "full")]


def test_partial_scope():
    html = (
        f"<p>Pine v. Oak, {cite(2, '20 Ga. 2')}, overruled on other grounds by "
        f"{cite(3, '30 Ga. 3')}. To the extent {cite(4, '40 Ga. 4')} holds otherwise, "
        f"we overrule {cite(4, '40 Ga. 4')}. We disapprove in part {cite(6, '60 Ga. 6')}.</p>"
    )
    assert found(html) == [
        (2, "passive", "partial"),
        (4, "active", "partial"),
        (6, "active", "partial"),
    ]


def test_negations_and_hypotheticals_are_ignored():
    for sentence in (
        "We decline to overrule {c}.",
        "We declined to overrule {c}.",
        "{c} has never been overruled.",
        "{c} was not overruled.",
        "Appellant asks us to overrule {c}.",
        "Appellee urges us to overrule {c}.",
        "{c} should be overruled.",
        "We would overrule {c} if we could.",
        "We need not overrule {c}.",
    ):
        assert found("<p>" + sentence.format(c=cite(2, "20 Ga. 2")) + "</p>") == [], sentence


def test_unlinked_mentions_and_self_citations_ignored():
    html = (
        "<p>Pine v. Oak, 20 Ga. 2, was overruled. We overrule Fir v. Yew, 40 Ga. 4.</p>"
        f"<p>We overrule {cite(OWN, '99 Ga. 9')} and links to "
        '<a href="https://example.org/opinion/5/x/">elsewhere</a>.</p>'
    )
    assert found(html) == []


def test_sentence_text_is_readable_and_capped():
    html = f"<p>Pine v. Oak, {cite(2, '20 Ga. App. 2')}, is overruled. " + "Filler. " * 80 + "</p>"
    statement = overrule_statements(html, OWN)[0]
    assert statement.sentence == "Pine v. Oak, 20 Ga. App. 2, is overruled."
    long = f"<p>Pine v. Oak, {cite(2, '20 Ga. 2')}, is overruled " + "and so on " * 60 + ".</p>"
    assert len(overrule_statements(long, OWN)[0].sentence) == 300


def test_sentences_do_not_split_on_abbreviations():
    assert split_sentences("Pine v. Oak Co. held so. See Ga. App. R. 1. Then U.S. law.") == [
        "Pine v. Oak Co. held so.",
        "See Ga. App. R. 1.",
        "Then U.S. law.",
    ]


# --- QA round 1 ---


def test_courtlistener_inline_pre_structure():
    html = inline_pre(
        "Smith v. Jones, ", (111, "250 Ga. 1"), " (1990), is overruled.\n\nNext paragraph."
    )
    assert found(html) == [(111, "passive", "full")]
    html = inline_pre("Accordingly, we overrule Smith v. Jones, ", (111, "250 Ga. 1"), ".")
    assert found(html) == [(111, "active", "full")]


def test_more_negated_and_requested_forms_are_ignored():
    for sentence in (
        "{c} has not been overruled.",
        "{c} hasn't been overruled.",
        "{c} was never expressly overruled.",
        "{c} has not been disapproved.",
        "Appellant asks that we overrule {c}.",
        "Appellant invites us to overrule {c}.",
        "The State urged this Court to overrule {c}.",
        "Appellee requests that we expressly overrule {c}.",
    ):
        assert found("<p>" + sentence.format(c=cite(2, "20 Ga. 2")) + "</p>") == [], sentence


def test_passive_verb_about_something_else_is_ignored():
    for sentence in (
        "In {c} (1990), the defendant's motion for new trial was overruled.",
        "Counsel relied on {c}, but the objection was overruled.",
        "In {c}, the demurrer was overruled.",
        "Pine v. Oak, {c}, a long-ago appeal about a fence line between two rural farms "
        "in the county, was overruled.",
    ):
        assert found("<p>" + sentence.format(c=cite(2, "20 Ga. 2")) + "</p>") == [], sentence


def test_parenthetical_overruled_on_other_grounds():
    html = (
        f"<p>See Pine v. Oak, {cite(2, '20 Ga. 2')} (1990) (overruled on other grounds by "
        f"Elm v. Ash, {cite(3, '30 Ga. 3')}).</p>"
    )
    assert found(html) == [(2, "passive", "partial")]


def test_reported_active_voice_does_not_mark_the_overruling_opinion():
    html = (
        f"<p>Brown v. Board, {cite(5, '260 Ga. 5')} (1995), overruled Smith v. Jones, "
        f"{cite(2, '20 Ga. 2')}.</p>"
    )
    assert all(target != 5 for target, _, _ in found(html))


# --- QA round 2 ---


def test_progeny_formula_is_still_overruled():
    for sentence in (
        "Smith v. Jones, {c} (1990), and its progeny are overruled.",
        "{c} and its progeny are hereby overruled.",
        "{c} (1990) and similar cases are hereby overruled.",
        "{c} and cases following it are overruled.",
    ):
        html = "<p>" + sentence.format(c=cite(2, "20 Ga. 2")) + "</p>"
        assert found(html) == [(2, "passive", "full")], sentence


def test_we_do_not_hesitate_to_overrule_is_not_a_negation():
    from lawyer_bot.ingest.opinion_text import NEGATION_RE

    assert NEGATION_RE.search("We do not hesitate to overrule Pine v. Oak.") is None
    assert NEGATION_RE.search("Pine v. Oak has not been overruled.") is not None
    # Not a negation, so a passive statement in the same sentence is still found.
    html = (
        f"<p>We do not hesitate to say that Pine v. Oak, {cite(2, '20 Ga. 2')}, is overruled.</p>"
    )
    assert found(html) == [(2, "passive", "full")]
