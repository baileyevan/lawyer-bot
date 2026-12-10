"""Load a dated Statute snapshot into the Corpus (brief R8, R9, R13).

Generic over Jurisdiction, so the California, Texas and federal runs can reuse it. One
section becomes one Authority with exactly one piece. The refresh is a single
transaction: Authorities are upserted, their pieces replaced, and Statutes of the same
Jurisdiction that are missing from the snapshot are deleted. Embeddings are reused when
the piece text and the model are unchanged, so a rerun computes none.
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import psycopg
from psycopg.types.json import Jsonb

from lawyer_bot.embedding import (
    Embedder,
    EmbeddingSetupError,
    check_dimension,
    check_vectors,
)
from lawyer_bot.ingest.errors import InputError
from lawyer_bot.ingest.models import StatuteSection

JURISDICTIONS = ("federal", "GA", "CA", "TX")
KIND = "statute"


@dataclass(frozen=True)
class StatuteSnapshot:
    jurisdiction: str
    release: str
    as_of_date: date
    sections: list[StatuteSection]


@dataclass
class LoadStats:
    loaded: int = 0
    removed: int = 0
    computed: int = 0
    reused: int = 0
    truncated: int = 0


@dataclass
class _Existing:
    text_sha256: str | None
    embedding_model: str | None
    embedding: str | None
    truncated: bool


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def vector_literal(vector: list[float]) -> str:
    """A pgvector text literal, e.g. `[0.1,-0.2]`."""
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


def open_embedder(factory: Callable[[], Embedder], embedding_model: str) -> Embedder:
    """Build the embedder, stopping if its dimension or model does not fit."""
    embedder = factory()
    check_dimension(embedder)
    if embedder.model_name != embedding_model:
        raise EmbeddingSetupError(
            f"embedder is {embedder.model_name}, but EMBEDDING_MODEL is {embedding_model}"
        )
    return embedder


def embed_checked(embedder: Embedder, texts: list[str]) -> tuple[list[list[float]], list[bool]]:
    """Vectors and truncation flags for `texts`, checked for count and shape."""
    vectors = embedder.embed(texts)
    check_vectors(vectors, len(texts), embedder.dimension)
    flags = [bool(flag) for flag in embedder.truncated(texts)]
    if len(flags) != len(texts):
        raise EmbeddingSetupError(f"embedding model returned {len(flags)} flags for {len(texts)}")
    return vectors, flags


def _existing_pieces(conn: psycopg.Connection, jurisdiction: str) -> dict[str, _Existing]:
    rows = conn.execute(
        """
        SELECT a.citation, p.metadata, p.embedding::text
        FROM authority a
        JOIN piece p ON p.authority_id = a.id AND p.position = 0
        WHERE a.kind = %s AND a.jurisdiction = %s
        """,
        [KIND, jurisdiction],
    ).fetchall()
    existing = {}
    for citation, metadata, embedding in rows:
        metadata = metadata or {}
        existing[citation] = _Existing(
            text_sha256=metadata.get("text_sha256"),
            embedding_model=metadata.get("embedding_model"),
            embedding=embedding,
            truncated=bool(metadata.get("embedding_truncated", False)),
        )
    return existing


def load_snapshot(
    conn: psycopg.Connection,
    snapshot: StatuteSnapshot,
    *,
    embedding_model: str,
    embedder_factory: Callable[[], Embedder],
) -> LoadStats:
    """Refresh the snapshot's Jurisdiction in the Corpus. Raises before writing anything
    if the snapshot is empty or the embedding model is unusable."""
    if snapshot.jurisdiction not in JURISDICTIONS:
        raise InputError(f"unknown Jurisdiction {snapshot.jurisdiction}")
    if not snapshot.sections:
        raise InputError(
            f"the {snapshot.jurisdiction} snapshot {snapshot.release} has no in-scope "
            "sections; refusing to load it (it would remove every "
            f"{snapshot.jurisdiction} Statute from the Corpus)"
        )
    citations = [s.citation for s in snapshot.sections]
    if len(set(citations)) != len(citations):
        raise InputError(f"the snapshot {snapshot.release} repeats a citation")

    texts = [s.piece_text() for s in snapshot.sections]
    hashes = [text_sha256(t) for t in texts]
    existing = _existing_pieces(conn, snapshot.jurisdiction)

    stats = LoadStats()
    embeddings: list[str | None] = [None] * len(texts)
    truncated = [False] * len(texts)
    to_compute: list[int] = []
    for i, section in enumerate(snapshot.sections):
        old = existing.get(section.citation)
        if (
            old is not None
            and old.embedding is not None
            and old.text_sha256 == hashes[i]
            and old.embedding_model == embedding_model
        ):
            embeddings[i] = old.embedding
            truncated[i] = old.truncated
            stats.reused += 1
        else:
            to_compute.append(i)

    model_name = embedding_model
    if to_compute:
        embedder = open_embedder(embedder_factory, embedding_model)
        batch = [texts[i] for i in to_compute]
        vectors, flags = embed_checked(embedder, batch)
        for i, vector, flag in zip(to_compute, vectors, flags, strict=True):
            embeddings[i] = vector_literal(vector)
            truncated[i] = bool(flag)
        stats.computed = len(to_compute)
    stats.truncated = sum(truncated)

    with conn.transaction():
        for i, section in enumerate(snapshot.sections):
            authority_id = conn.execute(
                """
                INSERT INTO authority
                    (kind, jurisdiction, citation, title, source_url, as_of_date, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (kind, jurisdiction, citation) DO UPDATE SET
                    title = EXCLUDED.title,
                    source_url = EXCLUDED.source_url,
                    as_of_date = EXCLUDED.as_of_date,
                    metadata = EXCLUDED.metadata
                RETURNING id
                """,
                [
                    KIND,
                    snapshot.jurisdiction,
                    section.citation,
                    section.heading,
                    section.source_url,
                    snapshot.as_of_date,
                    Jsonb(section.authority_metadata(snapshot.release)),
                ],
            ).fetchone()[0]
            conn.execute(
                "DELETE FROM piece WHERE authority_id = %s AND position <> 0", [authority_id]
            )
            piece_metadata = {
                "text_sha256": hashes[i],
                "embedding_model": model_name,
                "embedding_truncated": truncated[i],
            }
            conn.execute(
                """
                INSERT INTO piece (authority_id, position, text, embedding, metadata)
                VALUES (%s, 0, %s, %s::vector, %s)
                ON CONFLICT (authority_id, position) DO UPDATE SET
                    text = EXCLUDED.text,
                    embedding = EXCLUDED.embedding,
                    metadata = EXCLUDED.metadata
                """,
                [authority_id, texts[i], embeddings[i], Jsonb(piece_metadata)],
            )
            stats.loaded += 1
        removed = conn.execute(
            """
            DELETE FROM authority
            WHERE kind = %s AND jurisdiction = %s AND NOT (citation = ANY(%s))
            """,
            [KIND, snapshot.jurisdiction, citations],
        )
        stats.removed = removed.rowcount
    return stats
