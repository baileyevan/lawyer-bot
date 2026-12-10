"""Milestone 3 AC7: finding Corpus Statute citations in Opinion text."""

from lawyer_bot.ingest.statute_cites import StatuteCitationFinder, find_ga


def test_ga_variants():
    text = (
        "Under O.C.G.A. § 44-7-34, OCGA § 9-3-33 and Ga. Code Ann. § 10-1-393.5 the rule "
        "applies; see also O. C. G. A. § 51-1-6 and OCGA §51-12-33(a)(2)."
    )
    assert find_ga(text) == {
        "O.C.G.A. § 44-7-34",
        "O.C.G.A. § 9-3-33",
        "O.C.G.A. § 10-1-393.5",
        "O.C.G.A. § 51-1-6",
        "O.C.G.A. § 51-12-33",
    }


def test_lists_subsections_and_ranges():
    assert find_ga("O.C.G.A. §§ 44-7-34, 44-7-35 and 44-7-36") == {
        "O.C.G.A. § 44-7-34",
        "O.C.G.A. § 44-7-35",
        "O.C.G.A. § 44-7-36",
    }
    assert find_ga("OCGA §§ 44-7-34 (a), 44-7-35 (b) (1)") == {
        "O.C.G.A. § 44-7-34",
        "O.C.G.A. § 44-7-35",
    }
    # A range is not expanded: only its ends are cited.
    assert find_ga("O.C.G.A. §§ 44-7-30 through 44-7-37") == {
        "O.C.G.A. § 44-7-30",
        "O.C.G.A. § 44-7-37",
    }


def test_decimal_and_sentence_end():
    assert find_ga("See OCGA § 9-11-67.1.") == {"O.C.G.A. § 9-11-67.1"}
    assert find_ga("Code § 44-7-34 and 44-7-35 alone") == set()


def test_only_corpus_statutes_count_and_missing_patterns_warn():
    finder = StatuteCitationFinder(
        [
            ("GA", "O.C.G.A. § 44-7-34"),
            ("CA", "Cal. Civ. Code § 1950.5"),
            ("CA", "Cal. Civ. Code § 1714"),
            ("federal", "15 U.S.C. § 1692"),
        ]
    )
    assert finder.find("O.C.G.A. §§ 44-7-34, 44-7-99; Cal. Civ. Code § 1950.5") == {
        "O.C.G.A. § 44-7-34"
    }
    assert finder.statutes_used == 1
    assert len(finder.warnings) == 2
    assert finder.warnings[0].startswith("no Statute citation pattern for CA yet")
    assert "federal" in finder.warnings[1]
