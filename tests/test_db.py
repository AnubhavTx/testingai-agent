"""Tests for the Chinook DB connection helper (T2.1 / D6, D16).

Locks the acceptance criteria: a SELECT runs against known tables, and the
default connection is read-only so the canonical database can't be mutated.
"""

import sqlite3

import pytest

from chinook_agent import db


def test_default_db_exists():
    assert db.DEFAULT_DB_PATH.exists()


def test_select_against_known_table():
    rows = db.query("SELECT CustomerId, Email FROM Customer ORDER BY CustomerId LIMIT 1")
    assert rows
    assert rows[0]["CustomerId"] == 1


def test_invoice_count_matches_documented_volume():
    # 412 invoices per data/chinook_schema.md (stock Chinook volume).
    [row] = db.query("SELECT COUNT(*) AS n FROM Invoice")
    assert row["n"] == 412


def test_rows_are_addressable_by_column_name():
    rows = db.query("SELECT Name FROM Genre LIMIT 1")
    assert isinstance(rows[0]["Name"], str)


def test_connection_is_read_only_by_default():
    with db.connection() as conn, pytest.raises(sqlite3.OperationalError):
        conn.execute("UPDATE Customer SET Email = 'x' WHERE CustomerId = 1")


# ── disposable copy + reset (T3.1 / D6) ──────────────────────────────────


def test_reset_disposable_db_creates_a_writable_copy(tmp_path):
    dest = tmp_path / "chinook.local.sqlite"
    returned = db.reset_disposable_db(dest)
    assert returned == dest
    assert dest.exists()
    # The copy is genuinely writable (unlike the read-only canonical handle).
    with db.disposable_connection(dest) as conn:
        conn.execute("UPDATE Customer SET Email = 'changed@x' WHERE CustomerId = 1")
        conn.commit()
        [row] = conn.execute("SELECT Email FROM Customer WHERE CustomerId = 1")
        assert row["Email"] == "changed@x"


def test_reset_restores_clean_state_and_never_touches_canonical(tmp_path):
    canonical_before = db.DEFAULT_DB_PATH.read_bytes()
    dest = tmp_path / "chinook.local.sqlite"

    db.reset_disposable_db(dest)
    with db.disposable_connection(dest) as conn:
        conn.execute("UPDATE Customer SET Email = 'changed@x' WHERE CustomerId = 1")
        conn.commit()

    # Reset wipes the write back to the canonical value.
    db.reset_disposable_db(dest)
    [row] = db.query("SELECT Email FROM Customer WHERE CustomerId = 1", db_path=dest)
    [canonical] = db.query("SELECT Email FROM Customer WHERE CustomerId = 1")
    assert row["Email"] == canonical["Email"]

    # The canonical file is byte-for-byte unchanged throughout.
    assert db.DEFAULT_DB_PATH.read_bytes() == canonical_before


def test_ensure_disposable_db_preserves_an_existing_copy(tmp_path):
    dest = tmp_path / "chinook.local.sqlite"
    db.reset_disposable_db(dest)
    with db.disposable_connection(dest) as conn:
        conn.execute("UPDATE Customer SET Email = 'kept@x' WHERE CustomerId = 1")
        conn.commit()

    # ensure_* is lazy create-only: an existing copy (and its writes) survive.
    assert db.ensure_disposable_db(dest) == dest
    [row] = db.query("SELECT Email FROM Customer WHERE CustomerId = 1", db_path=dest)
    assert row["Email"] == "kept@x"
