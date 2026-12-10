"""Load a selected Opinion snapshot into the Corpus (R8, R11, R12, R13, R17).

`opinions.jsonl` is streamed, never held in memory whole:
  1. pieces are built and their text hashes collected (no writes);
  2. embeddings are taken from the cache, then from any existing Opinion piece with the
     same text and model, and the rest are computed in batches of at most 512 texts and
     appended to a resumable cache file, so an interrupted run never recomputes a
     finished batch;
  3. one transaction removes Opinions missing from the snapshot, upserts the rest,
     replaces their pieces in position order and recomputes every overruled mark.
Only rows with kind = 'opinion' are ever inserted, updated or deleted.
"""

import json
import os
import re
import sys
from array import array
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from lawyer_bot.embedding import EMBEDDING_DIMENSION, Embedder
from lawyer_bot.ingest.errors import IngestError, InputError
from lawyer_bot.ingest.load import embed_checked, open_embedder, text_sha256, vector_literal
from lawyer_bot.ingest.opinion_text import group_paragraphs, piece_header, piece_text

KIND = "opinion"
BATCH_SIZE = 512
MIN_LAST_PIECE_CHARS = 500
SHA_BYTES = 64


# --- embedding cache ---


class EmbeddingCache:
    """Fixed-size binary records: sha256 hex (64 bytes), truncated flag (1 byte) and the
    vector as little-endian float32. A torn last record (an interrupted write) is
    dropped on open. Only an index of sha -> record number is held in memory."""

    def __init__(self, path: Path, dimension: int = EMBEDDING_DIMENSION) -> None:
        self.path = path
        self.dimension = dimension
        self.record_size = SHA_BYTES + 1 + 4 * dimension
        self.index: dict[str, int] = {}
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.touch()
        size = path.stat().st_size
        whole = size // self.record_size
        if size != whole * self.record_size:
            with path.open("r+b") as fh:
                fh.truncate(whole * self.record_size)
        with path.open("rb") as fh:
            for number in range(whole):
                fh.seek(number * self.record_size)
                sha = fh.read(SHA_BYTES).decode("ascii", errors="replace")
                self.index.setdefault(sha, number)

    def __contains__(self, sha: str) -> bool:
        return sha in self.index

    def __len__(self) -> int:
        return len(self.index)

    def append(self, items: list[tuple[str, list[float], bool]]) -> None:
        """Append one batch and flush it to disk before returning."""
        number = (self.path.stat().st_size) // self.record_size
        with self.path.open("ab") as fh:
            for sha, vector, flag in items:
                if len(vector) != self.dimension:
                    raise IngestError("embedding cache: vector has the wrong dimension")
                values = array("f", vector)
                if sys.byteorder == "big":
                    values.byteswap()
                fh.write(sha.encode("ascii") + (b"\x01" if flag else b"\x00") + values.tobytes())
                self.index.setdefault(sha, number)
                number += 1
            fh.flush()
            os.fsync(fh.fileno())

    def get(self, sha: str) -> tuple[str, bool]:
        """The pgvector literal and truncated flag stored for `sha`."""
        with self.path.open("rb") as fh:
            fh.seek(self.index[sha] * self.record_size + SHA_BYTES)
            data = fh.read(1 + 4 * self.dimension)
        values = array("f")
        values.frombytes(data[1:])
        if sys.byteorder == "big":
            values.byteswap()
        return vector_literal(list(values)), data[0] == 1


def cache_path(directory: Path, model: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9.-]+", "_", model).strip("_") or "model"
    return directory / f"embeddings-{slug}.bin"


# --- records and pieces ---


@dataclass(frozen=True)
class Piece:
    text: str
    sha: str
    metadata: dict[str, Any]


@dataclass
class _Info:
    """What the overruled recompute needs about one Opinion."""

    cluster_id: int
    date_filed: str
    court_id: str
    court_level: str
    jurisdiction: str
    citation: str
    case_name: str
    overrules: list[dict[str, Any]]


@dataclass
class OpinionLoadStats:
    loaded: int = 0
    removed: int = 0
    pieces: int = 0
    computed: int = 0
    reused: int = 0
    truncated: int = 0
    overruled_full: int = 0
    overruled_partial: int = 0


def iter_records(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict) or not isinstance(record["cluster_id"], int):
                    raise TypeError("not a record")
            except (ValueError, KeyError, TypeError) as exc:
                raise IngestError(f"{path.name} line {line_number} is not a valid record") from exc
            yield record


def record_pieces(record: dict[str, Any], max_chars: int) -> list[Piece]:
    """The pieces of one Opinion: whole paragraphs under a header line (AC11, AC12)."""
    try:
        header = piece_header(
            record["case_name"], record["citation"], record["court_citation"], record["year"]
        )
        pieces: list[Piece] = []
        for opinion in record["opinions"]:
            drafts = group_paragraphs(opinion["paragraphs"], max_chars, MIN_LAST_PIECE_CHARS)
            for draft in drafts:
                text = piece_text(header, draft.text)
                sha = text_sha256(text)
                pieces.append(
                    Piece(
                        text,
                        sha,
                        {
                            "case_name": record["case_name"],
                            "court": record["court_name"],
                            "court_id": record["court_id"],
                            "year": record["year"],
                            "citation": record["citation"],
                            "source_url": record["source_url"],
                            "paragraph_start": draft.paragraph_start,
                            "paragraph_end": draft.paragraph_end,
                            "opinion_id": opinion["opinion_id"],
                            "text_sha256": sha,
                        },
                    )
                )
    except (KeyError, TypeError) as exc:
        raise IngestError(f"Opinion record {record.get('cluster_id')} is incomplete") from exc
    return pieces


def authority_metadata(record: dict[str, Any], snapshot: str) -> dict[str, Any]:
    return {
        "cluster_id": record["cluster_id"],
        "opinion_ids": [o["opinion_id"] for o in record["opinions"]],
        "court_id": record["court_id"],
        "court_name": record["court_name"],
        "court_level": record["court_level"],
        "covered_states": record["covered_states"],
        "date_filed": record["date_filed"],
        "year": record["year"],
        "citations": record["citations"],
        "citation_count": record["citation_count"],
        "docket_number": record["docket_number"],
        "practice_areas": record["practice_areas"],
        "selected_by": record["selected_by"],
        "snapshot": snapshot,
    }


# --- overruled marking (R12) ---


def can_overrule(a: _Info, b: _Info) -> bool:
    """Whether A's court has the authority to overrule B's: the same court, or a state
    supreme court over an intermediate appellate court of the same state."""
    if a.court_id == b.court_id:
        return True
    return (
        a.court_level == "state_supreme"
        and b.court_level == "state_appellate"
        and a.jurisdiction == b.jurisdiction
    )


def overruled_marks(infos: dict[int, _Info]) -> dict[int, list[dict[str, Any]]]:
    """Evidence per overruled cluster: a later Opinion in the Corpus says so, and, for
    the active form, its court has the authority to overrule."""
    marks: dict[int, list[dict[str, Any]]] = {}
    for a in sorted(infos.values(), key=lambda i: (i.date_filed, i.cluster_id)):
        for statement in a.overrules:
            b = infos.get(statement.get("target_cluster_id"))
            if b is None or b.cluster_id == a.cluster_id:
                continue
            if not (a.date_filed and b.date_filed and a.date_filed > b.date_filed):
                continue
            if statement.get("form") == "active" and not can_overrule(a, b):
                continue
            evidence = {
                "citation": a.citation,
                "case_name": a.case_name,
                "cluster_id": a.cluster_id,
                "form": statement.get("form"),
                "scope": statement.get("scope"),
                "sentence": statement.get("sentence"),
            }
            entries = marks.setdefault(b.cluster_id, [])
            if evidence not in entries:
                entries.append(evidence)
    return marks


def _recompute_overruled(
    conn: psycopg.Connection, infos: dict[int, _Info], stats: OpinionLoadStats
) -> None:
    conn.execute(
        """
        UPDATE authority SET overruled = false, overruled_evidence = '[]'::jsonb
        WHERE kind = %s AND (overruled OR overruled_evidence <> '[]'::jsonb)
        """,
        [KIND],
    )
    for cluster_id, evidence in sorted(overruled_marks(infos).items()):
        conn.execute(
            """
            UPDATE authority SET overruled = true, overruled_evidence = %s
            WHERE kind = %s AND metadata->>'cluster_id' = %s
            """,
            [Jsonb(evidence), KIND, str(cluster_id)],
        )
        if any(e["scope"] == "full" for e in evidence):
            stats.overruled_full += 1
        else:
            stats.overruled_partial += 1


# --- the load ---


def _reuse_from_database(
    conn: psycopg.Connection, shas: list[str], model: str, cache: EmbeddingCache
) -> int:
    reused = 0
    for start in range(0, len(shas), BATCH_SIZE):
        chunk = shas[start : start + BATCH_SIZE]
        rows = conn.execute(
            """
            SELECT DISTINCT ON (p.metadata->>'text_sha256')
                p.metadata->>'text_sha256', p.embedding::text,
                coalesce((p.metadata->>'embedding_truncated')::boolean, false)
            FROM piece p
            JOIN authority a ON a.id = p.authority_id
            WHERE a.kind = %s
              AND p.embedding IS NOT NULL
              AND p.metadata->>'embedding_model' = %s
              AND p.metadata->>'text_sha256' = ANY(%s)
            """,
            [KIND, model, chunk],
        ).fetchall()
        items = []
        for sha, embedding, flag in rows:
            vector = [float(x) for x in embedding.strip("[]").split(",")]
            if len(vector) == cache.dimension:
                items.append((sha, vector, bool(flag)))
        if items:
            cache.append(items)
            reused += len(items)
    return reused


def load_opinions(
    conn: psycopg.Connection,
    records_path: Path,
    *,
    snapshot: str,
    as_of_date: date,
    max_piece_chars: int,
    cache_dir: Path,
    embedding_model: str,
    embedder_factory: Callable[[], Embedder],
    batch_size: int = BATCH_SIZE,
) -> OpinionLoadStats:
    """Refresh the Opinions in the Corpus from one snapshot. Raises before any database
    write if the selection is empty or the embedding model is unusable."""
    if not 0 < batch_size <= BATCH_SIZE:
        raise InputError(f"embedding batch size must be between 1 and {BATCH_SIZE}")
    stats = OpinionLoadStats()

    # 1. pieces and hashes (no writes)
    cluster_ids: list[int] = []
    citations: set[str] = set()
    infos: dict[int, _Info] = {}
    needed: dict[str, None] = {}
    for record in iter_records(records_path):
        cluster_id = record["cluster_id"]
        if cluster_id in infos:
            raise IngestError(f"cluster {cluster_id} appears twice in {records_path.name}")
        pieces = record_pieces(record, max_piece_chars)
        if not pieces:
            raise IngestError(f"cluster {cluster_id} has no text in {records_path.name}")
        key = f"{record['jurisdiction']}|{record['citation']}"
        if key in citations:
            raise IngestError(f"citation {record['citation']} appears twice")
        citations.add(key)
        cluster_ids.append(cluster_id)
        infos[cluster_id] = _Info(
            cluster_id,
            record["date_filed"] or "",
            record["court_id"],
            record["court_level"],
            record["jurisdiction"],
            record["citation"],
            record["case_name"],
            list(record.get("overrules") or []),
        )
        for piece in pieces:
            needed.setdefault(piece.sha, None)
        stats.pieces += len(pieces)
    if not cluster_ids:
        raise InputError(
            f"the Opinion snapshot {snapshot} selected no Opinions; refusing to load it "
            "(it would remove every Opinion from the Corpus)"
        )

    # 2. embeddings: cache, then existing pieces, then the model in batches
    cache = EmbeddingCache(cache_path(cache_dir, embedding_model))
    missing = [sha for sha in needed if sha not in cache]
    _reuse_from_database(conn, missing, embedding_model, cache)
    missing_set = {sha for sha in missing if sha not in cache}
    if missing_set:
        embedder = open_embedder(embedder_factory, embedding_model)
        batch: dict[str, str] = {}
        for record in iter_records(records_path):
            for piece in record_pieces(record, max_piece_chars):
                if piece.sha in missing_set and piece.sha not in batch:
                    batch[piece.sha] = piece.text
                    if len(batch) >= batch_size:
                        stats.computed += _embed_batch(embedder, batch, cache)
                        missing_set -= batch.keys()
                        batch = {}
        if batch:
            stats.computed += _embed_batch(embedder, batch, cache)
    stats.reused = stats.pieces - stats.computed

    # 3. one transaction
    with conn.transaction():
        removed = conn.execute(
            """
            DELETE FROM authority
            WHERE kind = %s AND NOT ((metadata->>'cluster_id') = ANY(%s))
            """,
            [KIND, [str(c) for c in cluster_ids]],
        )
        stats.removed = removed.rowcount
        for record in iter_records(records_path):
            pieces = record_pieces(record, max_piece_chars)
            stats.truncated += _write_opinion(
                conn, record, pieces, snapshot, as_of_date, embedding_model, cache
            )
            stats.loaded += 1
        _recompute_overruled(conn, infos, stats)
    return stats


def _embed_batch(embedder: Embedder, batch: dict[str, str], cache: EmbeddingCache) -> int:
    shas = list(batch)
    vectors, flags = embed_checked(embedder, [batch[s] for s in shas])
    cache.append(list(zip(shas, vectors, flags, strict=True)))
    return len(shas)


def _write_opinion(
    conn: psycopg.Connection,
    record: dict[str, Any],
    pieces: list[Piece],
    snapshot: str,
    as_of_date: date,
    embedding_model: str,
    cache: EmbeddingCache,
) -> int:
    authority_id = conn.execute(
        """
        INSERT INTO authority
            (kind, jurisdiction, citation, title, source_url, as_of_date, metadata)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT ((metadata->>'cluster_id')) WHERE kind = 'opinion' DO UPDATE SET
            jurisdiction = EXCLUDED.jurisdiction,
            citation = EXCLUDED.citation,
            title = EXCLUDED.title,
            source_url = EXCLUDED.source_url,
            as_of_date = EXCLUDED.as_of_date,
            metadata = EXCLUDED.metadata
        RETURNING id
        """,
        [
            KIND,
            record["jurisdiction"],
            record["citation"],
            record["case_name"],
            record["source_url"],
            as_of_date,
            Jsonb(authority_metadata(record, snapshot)),
        ],
    ).fetchone()[0]
    truncated = 0
    for position, piece in enumerate(pieces):
        embedding, flag = cache.get(piece.sha)
        truncated += flag
        metadata = {
            **piece.metadata,
            "embedding_model": embedding_model,
            "embedding_truncated": flag,
        }
        conn.execute(
            """
            INSERT INTO piece (authority_id, position, text, embedding, metadata)
            VALUES (%s, %s, %s, %s::vector, %s)
            ON CONFLICT (authority_id, position) DO UPDATE SET
                text = EXCLUDED.text,
                embedding = EXCLUDED.embedding,
                metadata = EXCLUDED.metadata
            """,
            [authority_id, position, piece.text, embedding, Jsonb(metadata)],
        )
    conn.execute(
        "DELETE FROM piece WHERE authority_id = %s AND position >= %s",
        [authority_id, len(pieces)],
    )
    return truncated
