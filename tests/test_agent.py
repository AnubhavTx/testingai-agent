"""Tests for agent assembly (T2.4 / D2, D3).

The structural tests run offline (no model call). The end-to-end test makes a
real model call and is skipped unless ANTHROPIC_API_KEY is set, so the default
gate stays fast and free.
"""

import os

import pytest
from langgraph.graph.state import CompiledStateGraph

from chinook_agent.agent import MODEL, build_agent
from chinook_agent.tools import ALL_TOOLS, get_invoices


def test_model_string_is_defined_in_one_place():
    # D3: the "model is one string" claim must be literally true.
    assert MODEL == "anthropic:claude-sonnet-4-6"


def test_get_invoices_is_registered():
    assert get_invoices in ALL_TOOLS


def test_build_agent_wires_model_and_tools(monkeypatch):
    # A fake key lets the model client construct; no network call is made here.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    agent = build_agent()
    assert isinstance(agent, CompiledStateGraph)
    assert {"model", "tools"} <= set(agent.nodes)


@pytest.mark.skipif(
    not os.getenv("CHINOOK_LIVE_TESTS"),
    reason="live model call; set CHINOOK_LIVE_TESTS=1 (with ANTHROPIC_API_KEY) to run",
)
def test_agent_answers_invoice_question_using_the_tool():
    agent = build_agent()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "How many invoices do I have?"}]},
        context={"customer_id": 1},
    )
    called = [m for m in result["messages"] if getattr(m, "name", None) == "get_invoices"]
    assert called, "agent did not call get_invoices"
    assert result["messages"][-1].content, "agent produced no answer"
