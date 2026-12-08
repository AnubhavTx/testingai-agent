"""Agent assembly — ``create_agent()`` over model + tools + prompt (D2, D3).

LangChain v1's ``create_agent()`` on the LangGraph runtime — **not** Deep Agents
(D2). The model is a single config string (D3), so swapping providers/models is
literally one line. The middleware stack (``MIDDLEWARE_STACK``) is composed on
here: HITL write-gating, the tool-call limit, and PII redaction (D7).

``build_agent()`` is the reusable builder (used by tests and the eval runner);
``graph`` is the module-level compiled instance that ``langgraph.json`` / Studio
load — the standard LangGraph entrypoint pattern (T2.5).

The builder takes ``system_prompt`` and ``middleware`` as parameters (defaulting
to the production prompt and full stack) so the eval runner can score config
**variants** — e.g. with the middleware off — through the same assembly path
(T6.4 / :mod:`chinook_agent.eval_runner`). Studio always loads the production
default.
"""

from __future__ import annotations

import os
from typing import Any

import langsmith
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from chinook_agent.context import ChinookContext
from chinook_agent.middleware import MIDDLEWARE_STACK
from chinook_agent.prompts import SYSTEM_PROMPT
from chinook_agent.tools import ALL_TOOLS

# The one place the model is named (D3). Opus 4.8 is the documented one-line
# upgrade: "anthropic:claude-opus-4-8".
MODEL = "anthropic:" + os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")


def build_agent(
    model: str = MODEL,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    middleware: list[AgentMiddleware[Any, Any, Any]] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Assemble the Chinook support agent.

    Wires the model, the privacy-scoped tools (``ALL_TOOLS``), the middleware
    stack, the runtime context schema (``ChinookContext``, carrying
    ``customer_id``), and the system prompt.

    ``system_prompt`` and ``middleware`` default to the production prompt and the
    full :data:`~chinook_agent.middleware.MIDDLEWARE_STACK`. The eval runner
    overrides them to score config **variants** (e.g. with the middleware off)
    through this same path — see :mod:`chinook_agent.eval_runner`. Passing
    ``middleware=None`` keeps the full stack; pass ``[]`` to compose no
    middleware at all.

    ``checkpointer`` is left ``None`` for the module-level ``graph``: Studio /
    ``langgraph dev`` supply persistence for HITL interrupts automatically.
    Programmatic callers that need to pause and resume (e.g. tests, the eval
    runner over write rows) pass one (``InMemorySaver``). Invoke with identity
    supplied in context::

        build_agent().invoke(
            {"messages": [{"role": "user", "content": "What did I spend?"}]},
            context={"customer_id": 23},
        )
    """
    return create_agent(
        model=model,
        tools=ALL_TOOLS,
        middleware=MIDDLEWARE_STACK if middleware is None else middleware,
        context_schema=ChinookContext,
        system_prompt=system_prompt,
        checkpointer=checkpointer,
    )


# The module-level compiled graph that LangGraph Studio / langgraph.json load,
# referenced as "chinook_agent/agent.py:graph". Exposing the compiled graph as a
# module variable is the standard LangGraph deployment entrypoint.
graph = build_agent()
