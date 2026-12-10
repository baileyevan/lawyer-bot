"""AC11-AC16, AC18: loading a Statute snapshot and the embedding migration (needs the db)."""

from datetime import date

import psycopg
import pytest

from fixtures.ga_odt import FakeEmbedder
from lawyer_bot.db import apply_schema
from lawyer_bot.embedding import EmbeddingSetupError
from lawyer_bot.ingest.errors import InputError
from lawyer_bot.ingest.load import StatuteSnapshot, load_snapshot, text_sha256
from lawyer_bot.ingest.models import StatuteSection

pytestmark = pytest.mark.db

MODEL = "BAAI/bge-m3"
AS_OF = date(2022, 11, 1)


def section(number, text="Synthetic text.", heading="Synthetic heading."):
    title, chapter, sec = number.split("-", 2)
    return StatuteSection(
        citation=f"O.C.G.A. § {number}",
        number=number,
        heading=heading,
        text=text,
        history="Ga. L. 1.",
        hierarchy=[
            "Georgia",
            f"Title {title} Synthetic",
            f"Chapter {chapter} Synthetic",
            f"§ {number}",
        ],
        title=title,
        chapter=chapter,
        article=None,
        part=None,
        section=sec,
        source_file=f"gov.ga.ocga.title.{int(title):02d}.odt",
        source_url=f"https://archive.org/download/x/gov.ga.ocga.title.{int(title):02d}.odt",
        practice_areas=["landlord_tenant"],
    )


def snapshot(*sections, release="release86.2022.11", as_of=AS_OF):
    return StatuteSnapshot("GA", release, as_of, list(sections))


def load(conn, snap, embedder=None):
    embedder = embedder or FakeEmbedder()
    stats = load_snapshot(conn, snap, embedding_model=MODEL, embedder_factory=lambda: embedder)
    return stats, embedder


def never():
    raise AssertionError("the model must not be loaded")


def insert_authority(conn, kind, jurisdiction, citation):
    authority_id = conn.execute(
        "INSERT INTO authority (kind, jurisdiction, citation, source_url, as_of_date) "
        "VALUES (%s, %s, %s, 'https://example.org', '2020-01-01') RETURNING id",
        [kind, jurisdiction, citation],
    ).fetchone()[0]
    conn.execute(
        "INSERT INTO piece (authority_id, position, text) VALUES (%s, 0, 'x'), (%s, 1, 'y')",
        [authority_id, authority_id],
    )
    return authority_id


def dump(conn):
    authorities = conn.execute(
        "SELECT id, kind, jurisdiction, citation, title, source_url, as_of_date, metadata "
        "FROM authority ORDER BY citation"
    ).fetchall()
    pieces = conn.execute(
        "SELECT id, authority_id, position, text, embedding::text, metadata "
        "FROM piece ORDER BY authority_id, position"
    ).fetchall()
    return authorities, pieces


@pytest.fixture
def conn(db_conn):
    apply_schema(db_conn)
    return db_conn


def test_upserts_authority_and_one_piece(conn):
    record = section("44-7-34", text="(a) Synthetic deposit rule.", heading="Deposits.")
    stats, embedder = load(conn, snapshot(record))
    assert (stats.loaded, stats.removed, stats.computed, stats.reused) == (1, 0, 1, 0)

    row = conn.execute(
        "SELECT id, kind, jurisdiction, citation, title, source_url, as_of_date, metadata "
        "FROM authority"
    ).fetchone()
    authority_id, kind, jurisdiction, citation, title, source_url, as_of, metadata = row
    assert (kind, jurisdiction, citation, title) == (
        "statute",
        "GA",
        "O.C.G.A. § 44-7-34",
        "Deposits.",
    )
    assert source_url == record.source_url
    assert as_of == AS_OF
    assert metadata == {
        "hierarchy": record.hierarchy,
        "title": "44",
        "chapter": "7",
        "article": None,
        "part": None,
        "section": "34",
        "history": "Ga. L. 1.",
        "release": "release86.2022.11",
        "practice_areas": ["landlord_tenant"],
    }

    pieces = conn.execute(
        "SELECT position, text, vector_dims(embedding), metadata FROM piece "
        "WHERE authority_id = %s",
        [authority_id],
    ).fetchall()
    expected_text = "O.C.G.A. § 44-7-34. Deposits.\n\n(a) Synthetic deposit rule."
    assert pieces == [
        (
            0,
            expected_text,
            1024,
            {
                "text_sha256": text_sha256(expected_text),
                "embedding_model": MODEL,
                "embedding_truncated": False,
            },
        )
    ]
    assert embedder.embedded == [expected_text]


def test_existing_pieces_are_replaced_by_one(conn):
    authority_id = insert_authority(conn, "statute", "GA", "O.C.G.A. § 44-7-34")
    load(conn, snapshot(section("44-7-34")))
    positions = conn.execute(
        "SELECT position FROM piece WHERE authority_id = %s", [authority_id]
    ).fetchall()
    assert positions == [(0,)]


def test_stale_ga_statutes_removed_others_untouched(conn):
    stale = insert_authority(conn, "statute", "GA", "O.C.G.A. § 1-1-1")
    keep = [
        insert_authority(conn, "opinion", "GA", "300 Ga. 1"),
        insert_authority(conn, "statute", "CA", "Cal. Civ. Code § 1950.5"),
        insert_authority(conn, "statute", "federal", "15 U.S.C. § 1692"),
        insert_authority(conn, "regulation", "federal", "12 C.F.R. § 1006.1"),
    ]
    stats, _ = load(conn, snapshot(section("44-7-34")))
    assert stats.removed == 1
    ids = {row[0] for row in conn.execute("SELECT id FROM authority")}
    assert stale not in ids
    assert set(keep) <= ids
    assert (
        conn.execute("SELECT count(*) FROM piece WHERE authority_id = %s", [stale]).fetchone()[0]
        == 0
    )
    for authority_id in keep:
        count = conn.execute(
            "SELECT count(*) FROM piece WHERE authority_id = %s", [authority_id]
        ).fetchone()[0]
        assert count == 2


def test_rerun_is_idempotent_and_computes_nothing(conn):
    snap = snapshot(section("44-7-34"), section("44-7-35"), section("9-3-33"))
    load(conn, snap)
    before = dump(conn)
    stats = load_snapshot(conn, snap, embedding_model=MODEL, embedder_factory=never)
    assert (stats.loaded, stats.removed, stats.computed, stats.reused) == (3, 0, 0, 3)
    assert dump(conn) == before


def test_changed_text_or_model_recomputes(conn):
    load(conn, snapshot(section("44-7-34"), section("44-7-35")))
    stats, embedder = load(conn, snapshot(section("44-7-34", text="Amended."), section("44-7-35")))
    assert (stats.computed, stats.reused) == (1, 1)
    assert len(embedder.embedded) == 1 and "Amended." in embedder.embedded[0]

    other = FakeEmbedder(model_name="other/model")
    stats = load_snapshot(
        conn,
        snapshot(section("44-7-34", text="Amended."), section("44-7-35")),
        embedding_model="other/model",
        embedder_factory=lambda: other,
    )
    assert (stats.computed, stats.reused) == (2, 0)


def test_null_embedding_is_recomputed(conn):
    load(conn, snapshot(section("44-7-34")))
    conn.execute("UPDATE piece SET embedding = NULL")
    stats, _ = load(conn, snapshot(section("44-7-34")))
    assert stats.computed == 1


def test_truncation_flag_and_count(conn):
    long = section("44-7-34", text=" ".join(["word"] * 50))
    short = section("44-7-35")
    stats, _ = load(conn, snapshot(long, short), FakeEmbedder(max_chars=100))
    assert stats.truncated == 1
    rows = dict(
        conn.execute(
            "SELECT a.citation, p.metadata->>'embedding_truncated' FROM piece p "
            "JOIN authority a ON a.id = p.authority_id"
        ).fetchall()
    )
    assert rows == {"O.C.G.A. § 44-7-34": "true", "O.C.G.A. § 44-7-35": "false"}
    # The full text is stored even though the embedding saw a truncated text.
    stored = conn.execute(
        "SELECT p.text FROM piece p JOIN authority a ON a.id = p.authority_id "
        "WHERE a.citation = 'O.C.G.A. § 44-7-34'"
    ).fetchone()[0]
    assert stored.endswith("word")
    assert len(stored) > 100
    stats = load_snapshot(
        conn, snapshot(long, short), embedding_model=MODEL, embedder_factory=never
    )
    assert stats.truncated == 1


def test_dimension_mismatch_writes_nothing(conn):
    insert_authority(conn, "statute", "GA", "O.C.G.A. § 1-1-1")
    before = dump(conn)
    with pytest.raises(EmbeddingSetupError, match="1024"):
        load(conn, snapshot(section("44-7-34")), FakeEmbedder(dimension=3))
    assert dump(conn) == before


def test_empty_snapshot_refused(conn):
    insert_authority(conn, "statute", "GA", "O.C.G.A. § 1-1-1")
    before = dump(conn)
    with pytest.raises(InputError, match="no in-scope sections"):
        load_snapshot(conn, snapshot(), embedding_model=MODEL, embedder_factory=never)
    assert dump(conn) == before


def test_failure_mid_load_rolls_back(conn):
    load(conn, snapshot(section("44-7-34")))
    before = dump(conn)
    bad = section("44-7-35")
    bad.source_url = None  # violates NOT NULL on the second insert
    with pytest.raises(psycopg.errors.NotNullViolation):
        load(conn, snapshot(section("44-7-36"), bad))
    assert dump(conn) == before


# --- AC18: migration of the Milestone 1 column ---

M1_PIECE = """
CREATE TABLE authority (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    kind TEXT NOT NULL, jurisdiction TEXT NOT NULL, citation TEXT NOT NULL,
    title TEXT, source_url TEXT NOT NULL, as_of_date DATE NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT authority_kind_jurisdiction_citation_key UNIQUE (kind, jurisdiction, citation)
);
CREATE TABLE piece (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    authority_id BIGINT NOT NULL REFERENCES authority (id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding vector,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    CONSTRAINT piece_authority_id_position_key UNIQUE (authority_id, position)
);
"""


def embedding_type(conn):
    return conn.execute(
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
        "WHERE attrelid = to_regclass('piece') AND attname = 'embedding'"
    ).fetchone()[0]


def test_migrates_milestone_1_column(db_conn):
    db_conn.execute(M1_PIECE)
    authority_id = db_conn.execute(
        "INSERT INTO authority (kind, jurisdiction, citation, source_url, as_of_date) "
        "VALUES ('statute', 'GA', 'c', 'u', '2020-01-01') RETURNING id"
    ).fetchone()[0]
    full = "[" + ",".join(["0.5"] * 1024) + "]"
    db_conn.execute(
        "INSERT INTO piece (authority_id, position, text, embedding) "
        "VALUES (%s, 0, 'small', '[1,2,3]'), (%s, 1, 'full', %s), (%s, 2, 'none', NULL)",
        [authority_id, authority_id, full, authority_id],
    )
    assert embedding_type(db_conn) == "vector"

    apply_schema(db_conn)
    assert embedding_type(db_conn) == "vector(1024)"
    rows = db_conn.execute(
        "SELECT text, vector_dims(embedding) FROM piece ORDER BY position"
    ).fetchall()
    assert rows == [("small", None), ("full", 1024), ("none", None)]

    apply_schema(db_conn)  # a second run is a no-op
    assert embedding_type(db_conn) == "vector(1024)"
    assert db_conn.execute("SELECT count(*) FROM piece").fetchone()[0] == 3


def test_fresh_schema_has_fixed_dimension(db_conn):
    apply_schema(db_conn)
    apply_schema(db_conn)
    assert embedding_type(db_conn) == "vector(1024)"


def test_wrong_dimension_rejected(conn):
    authority_id = insert_authority(conn, "statute", "GA", "c")
    with pytest.raises(psycopg.errors.DataException):
        conn.execute(
            "INSERT INTO piece (authority_id, position, text, embedding) "
            "VALUES (%s, 5, 't', '[1,2,3]')",
            [authority_id],
        )
