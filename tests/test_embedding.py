"""AC10-AC12: the embedder, with sentence-transformers faked."""

import subprocess
import sys
import types

import pytest

from fixtures.ga_odt import FakeEmbedder
from lawyer_bot.config import Settings
from lawyer_bot.embedding import (
    EMBEDDING_DIMENSION,
    Embedder,
    EmbeddingSetupError,
    SentenceTransformerEmbedder,
    check_dimension,
    get_embedder,
    require_extra,
)


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=True, truncation=False):
        return {"input_ids": [0] * (len(text.split()) + 2)}


class FakeArray(list):
    pass


class FakeSentenceTransformer:
    instances: list["FakeSentenceTransformer"] = []
    dimension = EMBEDDING_DIMENSION

    def __init__(self, name, device=None):
        self.name = name
        self.device = device
        self.max_seq_length = 6
        self.tokenizer = FakeTokenizer()
        self.encode_calls = []
        FakeSentenceTransformer.instances.append(self)

    def get_sentence_embedding_dimension(self):
        return self.dimension

    def encode(self, texts, **kwargs):
        self.encode_calls.append((list(texts), kwargs))
        return [FakeArray([0.0] * self.dimension) for _ in texts]


@pytest.fixture
def fake_libs(monkeypatch):
    FakeSentenceTransformer.instances = []
    FakeSentenceTransformer.dimension = EMBEDDING_DIMENSION
    st = types.ModuleType("sentence_transformers")
    st.SentenceTransformer = FakeSentenceTransformer
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "sentence_transformers", st)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


def test_dimension_constant():
    assert EMBEDDING_DIMENSION == 1024


def test_fake_embedder_satisfies_protocol():
    assert isinstance(FakeEmbedder(), Embedder)


def test_importing_embedding_does_not_import_the_model_library():
    code = "import sys, lawyer_bot.embedding; print('sentence_transformers' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"


def test_settings_defaults():
    settings = Settings(_env_file=None)
    assert settings.embedding_model == "BAAI/bge-m3"
    assert settings.embedding_device == "auto"


def test_builds_on_cuda_with_normalised_batches(fake_libs):
    embedder = get_embedder(Settings(_env_file=None, embedding_batch_size=4))
    assert isinstance(embedder, SentenceTransformerEmbedder)
    model = FakeSentenceTransformer.instances[-1]
    assert (model.name, model.device) == ("BAAI/bge-m3", "cuda")
    vectors = embedder.embed(["a", "b"])
    assert len(vectors) == 2 and len(vectors[0]) == EMBEDDING_DIMENSION
    _, kwargs = model.encode_calls[-1]
    assert kwargs["normalize_embeddings"] is True
    assert kwargs["batch_size"] == 4
    assert embedder.embed([]) == []


def test_auto_falls_back_to_cpu_with_warning(fake_libs):
    fake_libs.cuda.is_available = lambda: False
    warnings = []
    embedder = SentenceTransformerEmbedder("m", device="auto", warn=warnings.append)
    assert embedder.device == "cpu"
    assert warnings and "CPU" in warnings[0]


def test_cuda_requested_but_missing(fake_libs):
    fake_libs.cuda.is_available = lambda: False
    with pytest.raises(EmbeddingSetupError, match="CUDA is not available"):
        SentenceTransformerEmbedder("m", device="cuda")


def test_truncation_detected_with_tokenizer(fake_libs):
    embedder = SentenceTransformerEmbedder("m")
    # max_seq_length is 6; the fake tokenizer adds 2 special tokens.
    assert embedder.truncated(["one two three four", "one two three four five"]) == [False, True]


def test_missing_extra_gives_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(EmbeddingSetupError, match="uv sync --extra embed"):
        require_extra()
    with pytest.raises(EmbeddingSetupError, match="uv sync --extra embed"):
        SentenceTransformerEmbedder("m")


def test_model_load_failure_is_one_line(fake_libs, monkeypatch):
    def boom(name, device=None):
        raise OSError("no such model\nlong traceback text")

    monkeypatch.setattr(sys.modules["sentence_transformers"], "SentenceTransformer", boom)
    with pytest.raises(EmbeddingSetupError) as exc_info:
        SentenceTransformerEmbedder("missing/model")
    assert "\n" not in str(exc_info.value)


def test_dimension_mismatch_detected(fake_libs):
    FakeSentenceTransformer.dimension = 768
    embedder = SentenceTransformerEmbedder("other/model")
    with pytest.raises(EmbeddingSetupError, match="768.*1024"):
        check_dimension(embedder)
    check_dimension(FakeEmbedder())
