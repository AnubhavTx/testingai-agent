"""Tests for PII redaction middleware (T5.3 / D7).

The structural tests run offline (no model call): they prove the redaction
middleware is wired into the stack and that, given a tool result carrying PII,
the ``before_model`` hook masks the email in agent state (which is what gets
traced) while leaving the user's input untouched (so the HITL write flow keeps
the new value). The end-to-end test makes a real model call and is skipped
unless CHINOOK_LIVE_TESTS is set.
"""

import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from chinook_agent.agent import build_agent
from chinook_agent.middleware import MIDDLEWARE_STACK, pii_email_middleware


def _redact_tool_result(content: str) -> str:
    """Run the PII middleware over a tool result, as the agent would.

    Mirrors the runtime: a tool result is a ``ToolMessage`` following the
    ``AIMessage`` that called the tool; ``PIIMiddleware`` redacts such messages
    in ``before_model``.
    """
    messages = [
        HumanMessage(content="show me my profile"),
        AIMessage(content="", tool_calls=[{"name": "get_profile", "args": {}, "id": "t1"}]),
        ToolMessage(content=content, tool_call_id="t1"),
    ]
    out = pii_email_middleware.before_model({"messages": messages}, None)
    if out:
        messages = out["messages"]
    return str(messages[-1].content)


def test_pii_middleware_is_in_the_stack():
    assert pii_email_middleware in MIDDLEWARE_STACK


def test_email_is_redacted_in_tool_results():
    redacted = _redact_tool_result('{"email": "luisg@embraer.com.br"}')
    assert "luisg@embraer.com.br" not in redacted
    assert "[REDACTED_EMAIL]" in redacted


def test_user_input_is_not_redacted():
    # Redacting input would scrub the new email out of an account-change request
    # and break the HITL write flow (T5.1); only tool results are redacted.
    messages = [HumanMessage(content="change my email to new_addr@example.com")]
    out = pii_email_middleware.before_model({"messages": messages}, None)
    if out:
        messages = out["messages"]
    assert "new_addr@example.com" in str(messages[0].content)


def test_redaction_applies_only_to_tool_results():
    assert pii_email_middleware.apply_to_tool_results is True
    assert pii_email_middleware.apply_to_input is False
    assert pii_email_middleware.apply_to_output is False


def test_build_agent_composes_with_pii_redaction(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    agent = build_agent(checkpointer=InMemorySaver())
    assert isinstance(agent, CompiledStateGraph)


@pytest.mark.skipif(
    not os.getenv("CHINOOK_LIVE_TESTS"),
    reason="live model call; set CHINOOK_LIVE_TESTS=1 (with ANTHROPIC_API_KEY) to run",
)
def test_profile_pii_is_redacted_in_trace_state():
    # End-to-end: ask for the profile; the get_profile tool result in the final
    # message state (what LangSmith traces) must carry no raw email.
    agent = build_agent(checkpointer=InMemorySaver())
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "What's my email on file?"}]},
        context={"customer_id": 1},
        config={"configurable": {"thread_id": "pii-test"}},
    )
    tool_results = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert tool_results, "expected get_profile to have run"
    for m in tool_results:
        content = str(m.content)
        assert "@" not in content or "[REDACTED_EMAIL]" in content
