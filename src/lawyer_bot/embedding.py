"""Local text embeddings for pieces of the Corpus (brief R17).

The real model runs with `sentence-transformers`, which lives in the optional `embed`
extra (`uv sync --extra embed`) because it brings in CUDA torch (several GB). It is
imported only when an embedder is built, so the rest of the project works without it.
"""

import importlib.util
import math
import sys
from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

from lawyer_bot.config import EmbeddingDevice, Settings

# Must equal the dimension of piece.embedding in schema.sql.
EMBEDDING_DIMENSION = 1024

EXTRA_HINT = "install the embedding model's dependencies with: uv sync --extra embed"


class EmbeddingSetupError(Exception):
    """The embedding model cannot be used as configured. The message is safe to print."""


@runtime_checkable
class Embedder(Protocol):
    """Turns piece texts into vectors of `dimension` floats."""

    model_name: str
    dimension: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one normalised vector per text, in order."""
        ...

    def truncated(self, texts: Sequence[str]) -> list[bool]:
        """For each text, whether it is longer than the model's maximum sequence length."""
        ...


def _warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


def require_extra() -> None:
    """Fail with a one-line hint if the `embed` extra is not installed."""
    try:
        spec = importlib.util.find_spec("sentence_transformers")
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        raise EmbeddingSetupError(f"sentence-transformers is not installed; {EXTRA_HINT}")


def check_dimension(embedder: Embedder) -> None:
    """Stop if the model's vectors do not fit piece.embedding."""
    if embedder.dimension != EMBEDDING_DIMENSION:
        raise EmbeddingSetupError(
            f"embedding model {embedder.model_name} gives {embedder.dimension}-dimensional "
            f"vectors, but the database expects {EMBEDDING_DIMENSION}"
        )


def check_vectors(vectors: list[list[float]], expected: int, dimension: int) -> None:
    """Stop if the model returned the wrong number or shape of vectors."""
    if len(vectors) != expected:
        raise EmbeddingSetupError(f"embedding model returned {len(vectors)} vectors for {expected}")
    for vector in vectors:
        if len(vector) != dimension or not all(math.isfinite(x) for x in vector):
            raise EmbeddingSetupError("embedding model returned a malformed vector")


class SentenceTransformerEmbedder:
    """An open embedding model run locally with sentence-transformers."""

    def __init__(
        self,
        model_name: str,
        *,
        device: EmbeddingDevice = "auto",
        batch_size: int = 8,
        warn: Callable[[str], None] = _warn,
    ) -> None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingSetupError(
                f"sentence-transformers is not installed; {EXTRA_HINT}"
            ) from exc

        cuda = bool(torch.cuda.is_available())
        if device == "auto":
            device = "cuda" if cuda else "cpu"
            if not cuda:
                warn("CUDA is not available; embedding on the CPU, which is much slower")
        elif device == "cuda" and not cuda:
            raise EmbeddingSetupError(
                "EMBEDDING_DEVICE=cuda but CUDA is not available; "
                "check the GPU driver or set EMBEDDING_DEVICE=auto"
            )

        try:
            self._model = SentenceTransformer(model_name, device=device)
        except Exception as exc:  # the library raises many types (OSError, HTTP, value)
            first_line = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
            raise EmbeddingSetupError(
                f"cannot load embedding model {model_name}: {first_line}"
            ) from exc

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.dimension = int(self._model.get_sentence_embedding_dimension() or 0)
        self.max_seq_length = int(self._model.max_seq_length)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in vector] for vector in vectors]

    def truncated(self, texts: Sequence[str]) -> list[bool]:
        tokenizer = self._model.tokenizer
        return [
            len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])
            > self.max_seq_length
            for text in texts
        ]


def get_embedder(settings: Settings) -> Embedder:
    """Build the configured embedding model. Raises EmbeddingSetupError if it cannot."""
    return SentenceTransformerEmbedder(
        settings.embedding_model,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
    )
