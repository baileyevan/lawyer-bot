"""Builders for evaluation tests: questions, a fake Corpus index and search results."""

from datetime import date

from lawyer_bot.evaluation import AuthorityRow, CorpusIndex, EvalQuestion, ExpectedAuthority
from lawyer_bot.retrieval import SearchResult

AS_OF = date(2022, 11, 1)
PIECE_TEXT = "PIECE-TEXT-MUST-NOT-LEAK"


def expected(citation: str, kind: str = "statute", jurisdiction: str = "GA", **extra):
    values = {"citation": citation, "kind": kind, "jurisdiction": jurisdiction, "why": "on point"}
    values.update(extra)
    return ExpectedAuthority(**values)


def question(
    qid: str,
    *items: ExpectedAuthority,
    question_type: str = "direct",
    practice_area: str | None = "landlord_tenant",
    landmark: bool = False,
    text: str | None = None,
) -> EvalQuestion:
    state = qid.split("-")[0]
    if question_type == "out_of_scope":
        practice_area = None
    return EvalQuestion(
        id=qid,
        state=state,
        practice_area=practice_area,
        question_type=question_type,
        question=text or f"question {qid}",
        landmark=landmark,
        expected=items,
    )


def corpus(*rows: tuple) -> CorpusIndex:
    """Rows of (authority_id, kind, citation[, overruled[, parallel citations]])."""
    built = []
    for row in rows:
        authority_id, kind, citation, *rest = row
        overruled = rest[0] if rest else False
        parallel = tuple(rest[1]) if len(rest) > 1 else ()
        built.append(AuthorityRow(authority_id, kind, citation, overruled, parallel))
    return CorpusIndex(built)


def search_result(authority_id: int, citation: str = "", *, piece_id: int | None = None, **kw):
    values = dict(
        piece_id=piece_id if piece_id is not None else authority_id * 100,
        authority_id=authority_id,
        position=0,
        text=PIECE_TEXT,
        kind="statute",
        jurisdiction="GA",
        citation=citation or f"cite-{authority_id}",
        title=None,
        source_url=f"https://example.test/{authority_id}",
        as_of_date=AS_OF,
        case_name=None,
        court=None,
        court_level=None,
        year=None,
        score=0.5,
        keyword_rank=None,
        vector_rank=None,
        citation_match=False,
    )
    values.update(kw)
    return SearchResult(**values)


class FakeSearch:
    """Returns a fixed list of results per question text and records every call."""

    def __init__(self, results_by_query: dict[str, list[SearchResult]] | None = None):
        self.results_by_query = results_by_query or {}
        self.calls: list[tuple[str, str, int]] = []

    def __call__(self, query: str, state: str, k: int) -> list[SearchResult]:
        self.calls.append((query, state, k))
        return list(self.results_by_query.get(query, []))
