"""Milestone 4 AC1, AC2, AC5, AC6: `search()` and `Retriever` with a fake store and embedder."""

import dataclasses
import subprocess
import sys
from contextlib import contextmanager
from datetime import date

import pytest

from fixtures.ga_odt import FakeEmbedder
from lawyer_bot.config import Settings
from lawyer_bot.embedding import EmbeddingSetupError
from lawyer_bot.retrieval import QueryError, Retriever, SearchResult, core, search
from lawyer_bot.retrieval.models import Candidate

CONN = object()  # the fake store never touches it


def candidate(piece_id, citation="O.C.G.A. § 44-7-34"):
    return Candidate(
        piece_id=piece_id,
        authority_id=piece_id,
        position=0,
        text="text",
        kind="statute",
        jurisdiction="GA",
        citation=citation,
        title="Heading",
        source_url="https://example.test",
        as_of_date=date(2022, 11, 1),
    )


class FakeStore:
    def __init__(self, citation=(), keyword=(), vector=()):
        self.rows = {"citation": list(citation), "keyword": list(keyword), "vector": list(vector)}
        self.calls = []
        self.in_timeout = False
        self.timeouts = []  # (ms, store calls made inside the block)

    @contextmanager
    def statement_timeout(self, conn, ms):
        start = len(self.calls)
        self.in_timeout = True
        try:
            yield
        finally:
            self.in_timeout = False
            self.timeouts.append((ms, [call[0] for call in self.calls[start:]]))

    def citation_pieces(self, conn, citations, state):
        self.calls.append(("citation", citations, state))
        return self.rows["citation"] if citations else []

    def keyword_candidates(self, conn, query, state, limit):
        self.calls.append(("keyword", query, state, limit))
        return self.rows["keyword"]

    def vector_candidates(self, conn, vector, state, limit):
        self.calls.append(("vector", len(vector), state, limit))
        return self.rows["vector"]


@pytest.fixture
def fake_store(monkeypatch):
    store = FakeStore(keyword=[candidate(1), candidate(2)], vector=[candidate(2)])
    for name in ("citation_pieces", "keyword_candidates", "vector_candidates"):
        monkeypatch.setattr(core.store, name, getattr(store, name))
    monkeypatch.setattr(core.store, "statement_timeout", store.statement_timeout)
    return store


def test_public_api():
    import lawyer_bot.retrieval as retrieval

    for name in ("search", "Retriever", "SearchResult", "QueryError"):
        assert hasattr(retrieval, name)
    assert dataclasses.is_dataclass(SearchResult)
    assert SearchResult.__dataclass_params__.frozen
    assert [f.name for f in dataclasses.fields(SearchResult)] == [
        "piece_id",
        "authority_id",
        "position",
        "text",
        "kind",
        "jurisdiction",
        "citation",
        "title",
        "source_url",
        "as_of_date",
        "case_name",
        "court",
        "court_level",
        "year",
        "score",
        "keyword_rank",
        "vector_rank",
        "citation_match",
    ]


def test_search_embeds_the_query_once_without_prefix(fake_store):
    embedder = FakeEmbedder()
    results = search(CONN, "  security deposit  ", state="ga", k=10, embedder=embedder)
    assert embedder.embedded == ["security deposit"]
    assert [r.piece_id for r in results] == [2, 1]
    assert ("keyword", "security deposit", "GA", 50) in fake_store.calls
    assert ("vector", 1024, "GA", 50) in fake_store.calls


def test_search_passes_typed_citations_and_pool(fake_store):
    search(CONN, "OCGA § 44-7-34 and 9-3-33", state="GA", k=20, embedder=FakeEmbedder())
    assert fake_store.calls[0] == ("citation", ["O.C.G.A. § 44-7-34", "O.C.G.A. § 9-3-33"], "GA")
    assert ("keyword", "OCGA § 44-7-34 and 9-3-33", "GA", 100) in fake_store.calls


def test_state_none_is_federal_only(fake_store):
    search(CONN, "deposit", state=None, embedder=FakeEmbedder())
    assert {call[2] for call in fake_store.calls} == {None}


@pytest.mark.parametrize(
    ("query", "state", "k"),
    [("", "GA", 10), ("  ", "GA", 10), ("x" * 1001, "GA", 10), ("q", "NY", 10), ("q", "GA", 0)],
)
def test_validation_happens_before_db_and_embedding(fake_store, query, state, k):
    embedder = FakeEmbedder()
    with pytest.raises(QueryError):
        search(CONN, query, state=state, k=k, embedder=embedder)
    assert fake_store.calls == [] and embedder.embedded == []


def test_dimension_mismatch_raises_before_db(fake_store):
    embedder = FakeEmbedder(model_name="other/model", dimension=768)
    with pytest.raises(EmbeddingSetupError, match="768"):
        search(CONN, "deposit", state="GA", embedder=embedder)
    assert fake_store.calls == []


def test_malformed_vector_raises(fake_store):
    class ShortEmbedder(FakeEmbedder):
        def embed(self, texts):
            return [[0.1] * 10 for _ in texts]

    with pytest.raises(EmbeddingSetupError, match="malformed"):
        search(CONN, "deposit", state="GA", embedder=ShortEmbedder())


def test_retriever_builds_the_embedder_once_and_lazily(fake_store):
    built = []

    def factory(settings):
        built.append(settings)
        return FakeEmbedder()

    settings = Settings(_env_file=None)
    retriever = Retriever(settings, embedder_factory=factory)
    assert built == []
    retriever.search(CONN, "deposit", state="GA")
    retriever.search(CONN, "landlord", state="GA", k=3)
    assert built == [settings]


def test_retriever_validates_before_building_the_embedder(fake_store):
    built = []
    retriever = Retriever(
        Settings(_env_file=None), embedder_factory=lambda s: built.append(s) or FakeEmbedder()
    )
    with pytest.raises(QueryError):
        retriever.search(CONN, " ", state="GA")
    assert built == []


def test_retriever_checks_the_dimension_on_build(fake_store):
    retriever = Retriever(
        Settings(_env_file=None),
        embedder_factory=lambda s: FakeEmbedder(model_name="m", dimension=384),
    )
    with pytest.raises(EmbeddingSetupError, match="384"):
        retriever.search(CONN, "deposit", state="GA")
    assert fake_store.calls == []


def test_retriever_with_default_factory_needs_the_extra(fake_store, monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    retriever = Retriever(Settings(_env_file=None))
    with pytest.raises(EmbeddingSetupError, match="uv sync --extra embed"):
        retriever.search(CONN, "deposit", state="GA")


_HEAVY = "[m for m in ('sentence_transformers', 'torch') if m in sys.modules]"


@pytest.mark.parametrize(
    "code",
    [
        "import lawyer_bot.retrieval",
        "import lawyer_bot.search",
        "from lawyer_bot.config import Settings\n"
        "from lawyer_bot.retrieval import Retriever\n"
        "Retriever(Settings(_env_file=None))",
    ],
)
def test_no_model_library_is_imported(code):
    script = f"import sys\n{code}\nprint({_HEAVY})"
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_cli_help_imports_no_model_library():
    script = (
        "import sys\n"
        "from lawyer_bot.search import main\n"
        "try:\n"
        "    main(['--help'])\n"
        "except SystemExit:\n"
        "    pass\n"
        f"print({_HEAVY}, file=sys.stderr)"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert "usage:" in result.stdout
    assert result.stderr.strip() == "[]"


# --- Milestone 6 AC28, AC29: unsupported characters and the statement timeout ---


@pytest.mark.parametrize("query", ["deposit\x00", "deposit \ud800", "\udfff"])
def test_nul_and_lone_surrogates_are_rejected_before_db_and_embedding(fake_store, query):
    embedder = FakeEmbedder()
    with pytest.raises(QueryError, match="unsupported characters") as exc_info:
        search(CONN, query, state="GA", embedder=embedder)
    assert "deposit" not in str(exc_info.value)
    assert fake_store.calls == [] and embedder.embedded == []


def test_all_three_store_calls_run_inside_one_statement_timeout(fake_store):
    search(CONN, "O.C.G.A. § 44-7-34 deposit", state="GA", embedder=FakeEmbedder())
    assert fake_store.timeouts == [
        (core.DEFAULT_STATEMENT_TIMEOUT_MS, ["citation", "keyword", "vector"])
    ]


def test_search_passes_the_timeout(fake_store):
    search(CONN, "deposit", state="GA", embedder=FakeEmbedder(), statement_timeout_ms=1234)
    assert fake_store.timeouts[0][0] == 1234


def test_embedding_happens_before_the_transaction(fake_store):
    seen = []

    class Recording(FakeEmbedder):
        def embed(self, texts):
            seen.append(fake_store.in_timeout)
            return super().embed(texts)

    search(CONN, "deposit", state="GA", embedder=Recording())
    assert seen == [False]


def test_retriever_passes_the_setting(fake_store, monkeypatch):
    monkeypatch.setenv("SEARCH_STATEMENT_TIMEOUT_MS", "777")
    retriever = Retriever(Settings(_env_file=None), embedder_factory=lambda s: FakeEmbedder())
    retriever.search(CONN, "deposit", state="GA")
    assert fake_store.timeouts[0][0] == 777


class RecordingConn:
    """Enough of a psycopg connection for `store.statement_timeout`."""

    def __init__(self):
        self.log = []

    @contextmanager
    def transaction(self):
        self.log.append("begin")
        yield
        self.log.append("commit")

    def execute(self, sql, params=None):
        self.log.append(sql)


def test_statement_timeout_sets_local_inside_a_transaction():
    from lawyer_bot.retrieval import store

    conn = RecordingConn()
    with store.statement_timeout(conn, 2500):
        conn.log.append("work")
    assert conn.log == ["begin", "SET LOCAL statement_timeout = 2500", "work", "commit"]


@pytest.mark.parametrize("ms", [0, -5, True, 1.5, "100"])
def test_statement_timeout_rejects_bad_values(ms):
    from lawyer_bot.retrieval import store

    conn = RecordingConn()
    with pytest.raises(ValueError):
        with store.statement_timeout(conn, ms):
            pass
    assert conn.log == []
