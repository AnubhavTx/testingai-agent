"""Tests for the tool-call limit middleware (T5.2 / D7).

Structural tests prove the guard is wired into the stack with the intended
configuration. The enforcement test drives a real ``create_agent`` with a fake
tool-calling model (no network) that asks for far more tool calls than the cap
allows, and asserts the over-limit calls are blocked cleanly — the run still
finishes with a normal answer, no crash.
"""

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

from chinook_agent.middleware import MIDDLEWARE_STACK, tool_call_limit_middleware
from chinook_agent.middleware.tool_call_limit import (
    TOOL_CALL_RUN_LIMIT,
    TOOL_CALL_THREAD_LIMIT,
)


def test_tool_call_limit_is_in_the_middleware_stack():
    assert tool_call_limit_middleware in MIDDLEWARE_STACK


def test_limits_are_configured_to_degrade_cleanly():
    # Defense-in-depth: a per-run burst cap plus a per-thread cumulative cap,
    # both blocking rather than raising.
    assert tool_call_limit_middleware.run_limit == TOOL_CALL_RUN_LIMIT
    assert tool_call_limit_middleware.thread_limit == TOOL_CALL_THREAD_LIMIT
    assert tool_call_limit_middleware.exit_behavior == "continue"


class _FakeToolCaller(BaseChatModel):
    """A model that requests one ``ping`` tool call every turn until it has
    emitted ``tool_turns`` of them, then returns a final answer. Offline."""

    tool_turns: int

    @property
    def _llm_type(self) -> str:
        return "fake-tool-caller"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN003 - test stub
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001, ANN003
        emitted = sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)
        if emitted < self.tool_turns:
            message = AIMessage(
                content="",
                tool_calls=[{"name": "ping", "args": {}, "id": f"call_{emitted}"}],
            )
        else:
            message = AIMessage(content="done")
        return ChatResult(generations=[ChatGeneration(message=message)])


def test_exceeding_the_cap_blocks_further_tool_calls_cleanly():
    executions = {"n": 0}

    @tool
    def ping() -> str:
        """Reply pong."""
        executions["n"] += 1
        return "pong"

    run_limit = 3
    agent = create_agent(
        model=_FakeToolCaller(tool_turns=6),  # asks for twice the cap
        tools=[ping],
        middleware=[ToolCallLimitMiddleware(run_limit=run_limit, exit_behavior="continue")],
    )

    result = agent.invoke({"messages": [{"role": "user", "content": "go"}]})

    # Only the first `run_limit` calls actually executed; the rest were blocked.
    assert executions["n"] == run_limit
    # The turn still ended cleanly with the model's normal answer — no exception.
    assert result["messages"][-1].content == "done"
