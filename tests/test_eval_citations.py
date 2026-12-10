"""Milestone 5 AC6, AC7: citation normalising and expected-Authority statuses."""

import pytest

from fixtures.evaluation import corpus
from lawyer_bot.evaluation import load_corpus_index, normalise_citation
from lawyer_bot.evaluation.corpus import CORPUS_INDEX_SQL

# --- AC6: normalise_citation ---


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("O.C.G.A. § 44-7-34", "OCGA §44-7-34"),
        ("O.C.G.A. § 44-7-34", "o.c.g.a.  §  44-7-34"),
        ("13 Cal.3d 804", "13 Cal. 3d 804"),
        ("687 S.W.2d 733", "687 SW2d 733"),
        ("Tex. Civ. Prac. & Rem. Code § 16.003", "Tex Civ Prac & Rem Code §16.003"),
        ("Guz v. Bechtel National, Inc.", "Guz v Bechtel National Inc"),
        ("12 C.F.R. § 1006.14", "12 CFR § 1006.14"),  # NFKC: no-break space
        ("O.C.G.A. § 44-7-34", "O.C.G.A. ＄44-7-34".replace("＄", "§ ")),
    ],
)
def test_equal_after_normalising(a, b):
    assert normalise_citation(a) == normalise_citation(b)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Cal. Civ. Code § 1950.5", "§ 19505"),
        ("Cal. Civ. Code § 1950.5", "Cal. Civ. Code § 19505"),
        ("O.C.G.A. § 9-11-67.1", "O.C.G.A. § 9-11-671"),
        ("13 Cal. 3d 804", "13 Cal. 3d 805"),
    ],
)
def test_different_after_normalising(a, b):
    assert normalise_citation(a) != normalise_citation(b)


def test_exact_form():
    assert normalise_citation("O.C.G.A. § 44-7-34") == "ocga§44-7-34"
    assert normalise_citation("Cal. Civ. Code § 1950.5") == "calcivcode§1950.5"
    assert normalise_citation("13 Cal. 3d 804") == "13cal3d804"
    assert normalise_citation("ＯＣＧＡ") == "ocga"  # fullwidth letters fold under NFKC


# --- AC7: CorpusIndex statuses ---


@pytest.fixture
def index():
    return corpus(
        (1, "statute", "O.C.G.A. § 44-7-34"),
        (2, "opinion", "13 Cal. 3d 804", False, ["13 Cal.3d 804", "532 P.2d 1226"]),
        (3, "opinion", "1 Ga. 1", True, ["99 S.E.2d 1"]),
    )


def test_statute_is_available(index):
    assert index.status("statute", "O.C.G.A. § 44-7-34") == "available"
    assert index.status("statute", "OCGA §44-7-34") == "available"
    assert index.lookup("statute", "O.C.G.A. § 44-7-34").authority_id == 1


def test_kind_is_part_of_the_key(index):
    assert index.status("opinion", "O.C.G.A. § 44-7-34") == "not_loaded"


def test_parallel_opinion_citation_resolves(index):
    assert index.status("opinion", "532 P.2d 1226") == "available"
    assert index.lookup("opinion", "532 P.2d 1226").authority_id == 2


def test_overruled_opinion(index):
    assert index.status("opinion", "1 Ga. 1") == "overruled"
    assert index.status("opinion", "99 S.E.2d 1") == "overruled"


def test_absent_is_not_loaded(index):
    assert index.status("statute", "Cal. Civ. Code § 1950.5") == "not_loaded"
    assert index.lookup("statute", "Cal. Civ. Code § 1950.5") is None


def test_own_citation_beats_another_opinions_parallel():
    index = corpus(
        (1, "opinion", "10 Ga. 1", False, ["20 S.E. 5"]),
        (2, "opinion", "20 S.E. 5"),
    )
    assert index.lookup("opinion", "20 S.E. 5").authority_id == 2


def test_resolve_any_ignores_kind_and_prefers_not_overruled():
    index = corpus((1, "opinion", "5 Ga. 5", True), (2, "statute", "5 Ga. 5"))
    assert index.resolve_any("5 Ga. 5").authority_id == 2
    assert index.resolve_any("6 Ga. 6") is None


class FakeConn:
    def __init__(self, rows):
        self.rows = rows
        self.queries = []

    def execute(self, sql, params=None):
        self.queries.append((sql, params))
        return self

    def fetchall(self):
        return self.rows


def test_load_corpus_index_reads_one_query():
    conn = FakeConn(
        [
            (1, "statute", "O.C.G.A. § 44-7-34", False, []),
            (2, "opinion", "13 Cal. 3d 804", False, ["532 P.2d 1226", 7, None, "  "]),
            (3, "opinion", "1 Ga. 1", True, {"not": "a list"}),
        ]
    )
    index = load_corpus_index(conn)
    assert conn.queries == [(CORPUS_INDEX_SQL, None)]
    assert index.status("statute", "O.C.G.A. § 44-7-34") == "available"
    assert index.lookup("opinion", "532 P.2d 1226").authority_id == 2
    assert index.status("opinion", "1 Ga. 1") == "overruled"
    assert len(index) == 4
