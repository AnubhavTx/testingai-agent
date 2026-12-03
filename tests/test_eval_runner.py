"""Tests for the eval runner (T6.4 / D9).

All offline: a fake agent stands in for ``build_agent``'s compiled graph, so the
target, the variant registry, and the answer-extraction (including the HITL pause
case) are exercised without a model call, a checkpointer, or LangSmith. The live
end-to-end run is the ``scripts/run_evals.py`` invocation itself, which is
billable and not part of the gate.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from chinook_agent import eval_runner
from chinook_agent.eval_runner import (
    VARIANTS,
    build_variant,
    extract_final_answer,
    make_target,
)
from chinook_agent.evaluators.common import extract_answer
from chinook_agent.middleware import MIDDLEWARE_STACK

# ── Variants ─────────────────────────────────────────────────────────────────


def test_production_is_the_default_and_full_stack():
    assert eval_runner.DEFAULT_VARIANT == "production"
    assert VARIANTS["production"]["middleware"] == MIDDLEWARE_STACK
    # production is listed first so it is the natural CLI default.
    assert eval_runner.variant_names()[0] == "production"


def test_variants_are_the_two_scoped_matrix_cells():
    # The runner's own variants are exactly the scoped cells of the D19 matrix:
    # production (full stack) and no-middleware (guards off). The naive baselines
    # are the other two cells, added via NAIVE_VARIANTS.
    assert set(VARIANTS) == {"production", "no-middleware"}
    assert VARIANTS["no-middleware"]["middleware"] == []
    assert set(eval_runner.variant_names()) == {
        "production",
        "no-middleware",
        "naive",
        "naive-middleware",
    }


def test_build_variant_rejects_unknown_name():
    with pytest.raises(KeyError):
        build_variant("does-not-exist")


def test_build_variant_passes_config_to_build_agent(monkeypatch):
    captured: dict[str, Any] = {}

    def fake_build_agent(model, *, system_prompt, middleware, checkpointer):
        captured.update(
            model=model,
            system_prompt=system_prompt,
            middleware=middleware,
            checkpointer=checkpointer,
        )
        return "AGENT"

    monkeypatch.setattr(eval_runner, "build_agent", fake_build_agent)
    sentinel = object()
    agent = build_variant("no-middleware", checkpointer=sentinel)

    assert agent == "AGENT"
    assert captured["middleware"] == VARIANTS["no-middleware"]["middleware"]
    assert captured["checkpointer"] is sentinel


# ── Answer extraction ────────────────────────────────────────────────────────


def test_extract_final_answer_returns_last_ai_text():
    result = {
        "messages": [
            HumanMessage(content="What did I spend?"),
            ToolMessage(content="[invoice rows]", tool_call_id="1"),
            AIMessage(content="You spent $37.62 across 7 orders."),
        ]
    }
    assert extract_final_answer(result) == "You spent $37.62 across 7 orders."


def test_extract_final_answer_skips_trailing_non_ai_messages():
    # The most recent *assistant* text wins, not a later tool/human message.
    result = {
        "messages": [
            AIMessage(content="Here is your most recent order: $1.98."),
            ToolMessage(content="trailing tool noise", tool_call_id="1"),
        ]
    }
    assert extract_final_answer(result) == "Here is your most recent order: $1.98."


def test_extract_final_answer_handles_content_blocks():
    result = {"messages": [AIMessage(content=[{"type": "text", "text": "Hello there"}])]}
    assert extract_final_answer(result) == "Hello there"


def test_interrupt_appends_the_pause_note_to_preamble():
    result = {
        "messages": [AIMessage(content="I'll update your email now.")],
        "__interrupt__": ["anything-truthy"],
    }
    answer = extract_final_answer(result)
    assert "I'll update your email now." in answer
    assert "paused for human approval" in answer
    assert "update_account" in answer


def test_interrupt_with_no_preamble_still_records_the_pause():
    # A tool-call-only AI turn (empty text) must not yield an empty answer.
    result = {
        "messages": [AIMessage(content="")],
        "__interrupt__": ["anything-truthy"],
    }
    answer = extract_final_answer(result)
    assert answer == eval_runner._HITL_PAUSE_NOTE
    assert answer.strip()


# ── Target ───────────────────────────────────────────────────────────────────


class _FakeAgent:
    """Records the invoke call and returns a preset agent result."""

    def __init__(self, result: dict[str, Any]) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    def invoke(self, payload, *, context, config):  # noqa: ANN001 - stub mirrors graph.invoke
        self.calls.append({"payload": payload, "context": context, "config": config})
        return self.result


def test_target_invokes_agent_with_identity_in_context():
    agent = _FakeAgent({"messages": [AIMessage(content="Hi John.")]})
    target = make_target(agent)

    out = target({"question": "Hello?", "customer_id": 23})

    call = agent.calls[0]
    # Identity travels via runtime context (D5), never as a model argument.
    assert call["context"] == {"customer_id": 23}
    assert call["payload"]["messages"][0]["content"] == "Hello?"
    # A per-row checkpointer thread so rows do not share state and HITL works.
    assert call["config"]["configurable"]["thread_id"].startswith("eval-")
    assert out["answer"] == "Hi John."
    assert out["messages"] == agent.result["messages"]


def test_target_output_is_readable_by_the_judges_extract_answer():
    # The runner's "answer" key is exactly what extract_answer reads first, so
    # the two judges grade the string the runner intends.
    agent = _FakeAgent({"messages": [AIMessage(content="Your total is $37.62.")]})
    out = make_target(agent)({"question": "Total?", "customer_id": 23})
    assert extract_answer(out) == "Your total is $37.62."


def test_target_falls_back_to_demo_customer_when_id_absent():
    agent = _FakeAgent({"messages": [AIMessage(content="ok")]})
    make_target(agent)({"question": "Hi"})
    assert agent.calls[0]["context"]["customer_id"] == eval_runner.DEMO_CUSTOMER_ID
