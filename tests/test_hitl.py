"""Tests for HITL write-gating on update_account (T5.1 / D7).

The structural tests run offline (no model call): they prove the write tool is
gated and the read tools are not. The end-to-end pause → approve → verify test
makes a real model call and is skipped unless CHINOOK_LIVE_TESTS is set.
"""

import os

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from chinook_agent import db
from chinook_agent.agent import build_agent
from chinook_agent.middleware import MIDDLEWARE_STACK, hitl_middleware


def test_only_the_write_tool_is_gated():
    # update_account requires approval; the read tools never pause.
    assert "update_account" in hitl_middleware.interrupt_on
    for read_tool in ("get_invoices", "get_profile", "search_catalog", "recommend_tracks"):
        assert read_tool not in hitl_middleware.interrupt_on


def test_hitl_is_in_the_middleware_stack():
    assert hitl_middleware in MIDDLEWARE_STACK


def test_build_agent_composes_with_a_checkpointer(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    agent = build_agent(checkpointer=InMemorySaver())
    assert isinstance(agent, CompiledStateGraph)


@pytest.mark.skipif(
    not os.getenv("CHINOOK_LIVE_TESTS"),
    reason="live model call; set CHINOOK_LIVE_TESTS=1 (with ANTHROPIC_API_KEY) to run",
)
def test_update_account_pauses_then_applies_on_approval():
    customer_id = 1
    new_email = "hitl_probe@example.com"
    db.reset_disposable_db()  # start from a pristine disposable copy

    agent = build_agent(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "hitl-test"}}

    # 1) Ask for a write — the agent should interrupt *before* mutating.
    paused = agent.invoke(
        {"messages": [{"role": "user", "content": f"Change my email to {new_email}"}]},
        context={"customer_id": customer_id},
        config=config,
    )
    assert paused.get("__interrupt__"), "expected an approval interrupt before the write"
    [row] = db.query(
        "SELECT Email FROM Customer WHERE CustomerId = ?",
        [customer_id],
        db_path=db.DISPOSABLE_DB_PATH,
    )
    assert row["Email"] != new_email, "nothing should be written before approval"

    # 2) Approve — resume — the write lands on the disposable copy.
    agent.invoke(
        Command(resume={"decisions": [{"type": "approve"}]}),
        context={"customer_id": customer_id},
        config=config,
    )
    [row] = db.query(
        "SELECT Email FROM Customer WHERE CustomerId = ?",
        [customer_id],
        db_path=db.DISPOSABLE_DB_PATH,
    )
    assert row["Email"] == new_email

    db.reset_disposable_db()  # leave no trace
