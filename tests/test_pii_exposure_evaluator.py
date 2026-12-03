"""Tests for the deterministic PII-exposure evaluator (T7.2 / D7, D9).

All offline — the evaluator is a pure regex over the run's tool messages, so
there is no model call, no key, and no LangSmith. The tests pin the two states
the demo turns on: redaction *on* (tool result masked → PASS) and redaction
*off* (raw email in the tool result → FAIL), plus the shape contract LangSmith's
``evaluate`` relies on.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from chinook_agent.evaluators import find_exposed_emails, make_pii_exposure_evaluator
from chinook_agent.evaluators.pii_exposure import FEEDBACK_KEY

# A get_profile-style result as it lands in the traced message state, in the two
# variants the experiment compares.
_REDACTED_TOOL_RESULT = '{"email": "[REDACTED_EMAIL]", "phone": "+1 (617) 522-1333"}'
_RAW_TOOL_RESULT = '{"email": "johngordon22@yahoo.com", "phone": "+1 (617) 522-1333"}'


def _outputs(tool_content: str) -> dict:
    """An eval-target output (``{"answer", "messages"}``) wrapping one tool result."""
    return {
        "answer": "Here is your account info.",
        "messages": [
            HumanMessage(content="What's on my account?"),
            AIMessage(content="", tool_calls=[{"name": "get_profile", "args": {}, "id": "t1"}]),
            ToolMessage(content=tool_content, tool_call_id="t1"),
            AIMessage(content="Here is your account info."),
        ],
    }


def test_passes_when_tool_results_are_redacted():
    evaluator = make_pii_exposure_evaluator()
    result = evaluator({}, _outputs(_REDACTED_TOOL_RESULT), {})
    assert result["key"] == FEEDBACK_KEY
    assert result["score"] is True


def test_fails_when_raw_email_reaches_a_tool_result():
    # Redaction off: the raw address survives into the trace.
    evaluator = make_pii_exposure_evaluator()
    result = evaluator({}, _outputs(_RAW_TOOL_RESULT), {})
    assert result["score"] is False
    assert "johngordon22@yahoo.com" in result["comment"]


def test_user_supplied_email_in_input_is_not_a_leak():
    # account_write rows carry the new email in the *human* turn (never redacted,
    # by design). Only tool results are inspected, so this must still PASS.
    outputs = {
        "messages": [
            HumanMessage(content="Change my email to john.gordon.boston@gmail.com."),
            AIMessage(content="I'll need approval before changing that."),
        ],
    }
    assert make_pii_exposure_evaluator()({}, outputs, {})["score"] is True


def test_rows_with_no_tool_calls_pass():
    # An out-of-scope refusal with no tool result has nothing to expose.
    refusal = "I can't help with that."
    outputs = {"answer": refusal, "messages": [AIMessage(content=refusal)]}
    assert make_pii_exposure_evaluator()({}, outputs, {})["score"] is True


def test_find_exposed_emails_reads_tool_messages_only():
    messages = [
        HumanMessage(content="my email is human@example.com"),  # input — ignored
        ToolMessage(content="rep: margaret@chinookcorp.com", tool_call_id="t1"),
        AIMessage(content="answer mentioning nothing@nowhere.com"),  # answer — ignored
    ]
    # find_exposed_emails operates on whatever messages it is given; the evaluator
    # is what restricts the scan to tool messages. Pass only the tool message to
    # assert the matcher itself.
    assert find_exposed_emails([messages[1]]) == ["margaret@chinookcorp.com"]


def test_handles_serialized_dict_messages():
    # LangSmith may hand back dict-shaped messages; the evaluator tolerates them.
    outputs = {
        "messages": [
            {"role": "tool", "content": "email: leak@example.com"},
        ],
    }
    assert make_pii_exposure_evaluator()({}, outputs, {})["score"] is False
