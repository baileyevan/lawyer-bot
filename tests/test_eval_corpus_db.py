"""Milestone 5 AC7, AC17 and Milestone 8 AC16: the Corpus index and scope SQL on a
throwaway schema (needs the db).

The test runs in its own schema; public.authority is never read or written.
"""

from datetime import date

import psycopg
import pytest
from psycopg.types.json import Jsonb

from lawyer_bot.db import apply_schema
from lawyer_bot.evaluation import ScopeRow, load_corpus_index, load_corpus_scope

pytestmark = pytest.mark.db

AS_OF = date(2022, 11, 1)


def add_authority(conn, kind, jurisdiction, citation, *, metadata=None, overruled=False):
    return conn.execute(
        """
        INSERT INTO authority
            (kind, jurisdiction, citation, source_url, as_of_date, metadata, overruled)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        RETURNING id
        """,
        [
            kind,
            jurisdiction,
            citation,
            f"https://example.test/{citation}",
            AS_OF,
            Jsonb(metadata or {}),
            overruled,
        ],
    ).fetchone()[0]


def test_load_corpus_index(db_conn):
    apply_schema(db_conn)
    statute = add_authority(
        db_conn,
        "statute",
        "GA",
        "O.C.G.A. § 44-7-34",
        # Statutes' metadata.citations (if any) are not parallel citations.
        metadata={"citations": ["O.C.G.A. § 1-1-1"]},
    )
    li = add_authority(
        db_conn,
        "opinion",
        "CA",
        "13 Cal. 3d 804",
        metadata={"cluster_id": 1, "citations": ["13 Cal.3d 804", "532 P.2d 1226", 5, None]},
    )
    overruled = add_authority(
        db_conn,
        "opinion",
        "GA",
        "100 Ga. 1",
        metadata={"cluster_id": 2, "citations": "not a list"},
        overruled=True,
    )

    index = load_corpus_index(db_conn)

    assert index.lookup("statute", "OCGA § 44-7-34").authority_id == statute
    assert index.status("statute", "O.C.G.A. § 1-1-1") == "not_loaded"
    assert index.status("opinion", "13 Cal. 3d 804") == "available"
    assert index.lookup("opinion", "532 P.2d 1226").authority_id == li
    assert index.status("opinion", "100 Ga. 1") == "overruled"
    assert index.lookup("opinion", "100 Ga. 1").authority_id == overruled
    assert index.status("opinion", "not a list") == "not_loaded"
    # The statute, Li (its "13 Cal.3d 804" folds into its own key), 532 P.2d 1226, overruled.
    assert len(index) == 4


def test_load_corpus_index_on_a_read_only_connection(test_schema_url):
    with psycopg.connect(test_schema_url, autocommit=True) as setup:
        apply_schema(setup)
        add_authority(setup, "statute", "GA", "O.C.G.A. § 9-3-33")
    with psycopg.connect(test_schema_url) as conn:
        conn.read_only = True
        index = load_corpus_index(conn)
    assert index.status("statute", "O.C.G.A. § 9-3-33") == "available"


# --- Milestone 8 AC16: the Corpus scope query ---


def test_load_corpus_scope_counts_by_jurisdiction_and_kind(test_schema_url):
    with psycopg.connect(test_schema_url, autocommit=True) as setup:
        apply_schema(setup)
        add_authority(setup, "statute", "GA", "O.C.G.A. § 44-7-34")
        add_authority(setup, "statute", "GA", "O.C.G.A. § 9-3-33")
        setup.execute(
            "INSERT INTO authority (kind, jurisdiction, citation, source_url, as_of_date) "
            "VALUES ('opinion', 'CA', '13 Cal. 3d 804', 'https://example.test/li', %s)",
            [date(2026, 9, 30)],
        )
        setup.execute(
            "INSERT INTO authority (kind, jurisdiction, citation, source_url, as_of_date) "
            "VALUES ('opinion', 'CA', '68 Cal. 2d 728', 'https://example.test/dillon', %s)",
            [date(2025, 6, 30)],
        )
    with psycopg.connect(test_schema_url) as conn:
        conn.read_only = True
        scope = load_corpus_scope(conn)
    assert scope == (
        ScopeRow("CA", "opinion", 2, date(2025, 6, 30), date(2026, 9, 30)),
        ScopeRow("GA", "statute", 2, AS_OF, AS_OF),
    )


def test_load_corpus_scope_of_an_empty_corpus(db_conn):
    apply_schema(db_conn)
    assert load_corpus_scope(db_conn) == ()
