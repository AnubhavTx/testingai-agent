"""Tests for update_account — real scoped write on the disposable copy (T4.4 / D4, D6).

Proves the write actually happens, lands **only** on the disposable copy (the
canonical DB is byte-for-byte untouched), is scoped to the context customer,
and exposes no identity argument. Every test points the write at an isolated
``tmp_path`` copy so it never clobbers the shared ``data/chinook.local.sqlite``.
"""

import sqlite3

import pytest
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.runtime import CONF, CONFIG_KEY_RUNTIME, Runtime

from chinook_agent import db
from chinook_agent.context import ChinookContext
from chinook_agent.tools import update_account
from chinook_agent.tools.update_account import FIELD_COLUMNS, _apply_update


def _runtime_config(customer_id: int | None) -> dict:
    context = ChinookContext(customer_id=customer_id)
    return {CONF: {CONFIG_KEY_RUNTIME: Runtime(context=context)}}


def _email(dest, customer_id: int) -> str:
    [row] = db.query("SELECT Email FROM Customer WHERE CustomerId = ?", [customer_id], db_path=dest)
    return row["Email"]


def test_write_persists_to_the_disposable_copy(tmp_path):
    dest = tmp_path / "chinook.local.sqlite"
    result = _apply_update(1, {"email": "new@example.com"}, dest=dest)

    assert result["before"]["email"] != "new@example.com"
    assert result["after"]["email"] == "new@example.com"
    assert result["updated_fields"] == ["email"]
    # The value is genuinely on disk, not just in the return value.
    assert _email(dest, 1) == "new@example.com"


def test_write_only_touches_the_context_customers_row(tmp_path):
    dest = tmp_path / "chinook.local.sqlite"
    others_before = {c: _email(db.ensure_disposable_db(dest), c) for c in (2, 7, 23, 59)}

    _apply_update(1, {"email": "scoped@example.com"}, dest=dest)

    assert _email(dest, 1) == "scoped@example.com"
    # No other customer's email moved — the UPDATE was scoped to customer 1.
    for c, before in others_before.items():
        assert _email(dest, c) == before


def test_canonical_database_is_never_modified(tmp_path):
    canonical_before = db.DEFAULT_DB_PATH.read_bytes()
    dest = tmp_path / "chinook.local.sqlite"

    _apply_update(1, {"email": "x@example.com", "city": "Brussels"}, dest=dest)

    assert db.DEFAULT_DB_PATH.read_bytes() == canonical_before


def test_multiple_fields_update_together(tmp_path):
    dest = tmp_path / "chinook.local.sqlite"
    result = _apply_update(
        1, {"phone": "+32 2 555 0100", "city": "Brussels", "country": "Belgium"}, dest=dest
    )

    assert set(result["updated_fields"]) == {"phone", "city", "country"}
    assert result["after"] == {
        "phone": "+32 2 555 0100",
        "city": "Brussels",
        "country": "Belgium",
    }


def test_empty_update_is_rejected(tmp_path):
    dest = tmp_path / "chinook.local.sqlite"
    with pytest.raises(ValueError, match="no fields"):
        _apply_update(1, {}, dest=dest)


def test_unknown_field_is_rejected(tmp_path):
    dest = tmp_path / "chinook.local.sqlite"
    with pytest.raises(ValueError, match="unknown profile field"):
        _apply_update(1, {"support_rep_id": 4}, dest=dest)


def test_missing_customer_fails_closed(tmp_path):
    dest = tmp_path / "chinook.local.sqlite"
    # No such customer -> refuse, rather than report a silent empty UPDATE.
    with pytest.raises(PermissionError):
        _apply_update(9999, {"email": "ghost@example.com"}, dest=dest)


def test_field_columns_exclude_identity_and_support_rep():
    # Neither the identity (owned by runtime context) nor the internal rep
    # assignment is editable through this tool.
    assert "CustomerId" not in FIELD_COLUMNS.values()
    assert "SupportRepId" not in FIELD_COLUMNS.values()


def test_tool_exposes_no_customer_id_argument():
    # The model can pass new field *values*, but never *whose* row is written.
    assert "customer_id" not in update_account.args
    assert set(update_account.args) == set(FIELD_COLUMNS)


def test_tool_reads_customer_from_runtime_context(tmp_path, monkeypatch):
    # Drive the @tool through the real get_runtime() path, with the write
    # redirected to an isolated copy so the shared disposable DB is untouched.
    dest = tmp_path / "chinook.local.sqlite"
    monkeypatch.setattr(db, "DISPOSABLE_DB_PATH", dest)

    token = var_child_runnable_config.set(_runtime_config(1))
    try:
        result = update_account.func(email="ctx@example.com")
    finally:
        var_child_runnable_config.reset(token)

    assert result["customer_id"] == 1
    assert result["after"]["email"] == "ctx@example.com"
    assert _email(dest, 1) == "ctx@example.com"


def test_write_is_committed_not_left_open(tmp_path):
    # After the helper returns, a fresh connection sees the change (committed).
    dest = tmp_path / "chinook.local.sqlite"
    _apply_update(1, {"email": "committed@example.com"}, dest=dest)
    with sqlite3.connect(dest) as conn:
        [(email,)] = conn.execute("SELECT Email FROM Customer WHERE CustomerId = 1")
    assert email == "committed@example.com"
