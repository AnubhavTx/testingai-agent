"""Agent middleware stack (D7) — one middleware per file (D15 amendment).

Three middlewares, each its own module: HITL write-gating (T5.1), the tool-call
limit (T5.2), and PII redaction (T5.3). (Summarization and model fallback were
cut as overkill for the demo — see the D7 amendment in the ADR.)
``MIDDLEWARE_STACK`` is the shared assembly point that ``agent.py`` passes to
``create_agent()``.

Order rationale (T5.6) — the order below is deliberate, not incidental.
``create_agent`` runs ``before_model`` hooks in list order and ``after_model``
hooks in **reverse** list order (the standard onion: first-listed is outermost,
so its ``after_model`` is the *last* thing to run before tools execute). Both
HITL and the tool-call limit act in ``after_model``; PII redaction acts in
``before_model``. Given those semantics:

1. ``hitl_middleware`` is **first** so its ``after_model`` runs **last** — the
   human approve/reject is the final gate immediately before any tool (the
   ``update_account`` write) executes. The trust boundary sits closest to the
   tool call; nothing downstream can slip a write past it.
2. ``tool_call_limit_middleware`` is **second**, so its ``after_model`` runs
   *before* HITL's. The runaway/cost cap filters the model's proposed tool calls
   first, so a human is only ever asked to approve a call that already cleared
   the cap — we never interrupt a person for a call the limit is about to block.
3. ``pii_email_middleware`` is **last**. It is a content transform, not a
   flow-control gate: it masks PII in tool results in ``before_model``, on the
   path to the model *and* to the LangSmith trace, so redaction lands before the
   value is ever recorded — independent of what the two control gates above
   decide. Keeping it below the gates keeps the stack reading control-flow-first,
   transform-last.
"""

from typing import Any

from langchain.agents.middleware import AgentMiddleware

from chinook_agent.middleware.hitl import hitl_middleware
from chinook_agent.middleware.pii_redaction import pii_email_middleware
from chinook_agent.middleware.tool_call_limit import tool_call_limit_middleware

# The composed middleware stack — every middleware listed explicitly so the
# composition and its deliberate order (see the module docstring) read
# top-to-bottom here rather than being hidden inside a bundle imported from
# another module.
#
# Explicitly typed because the individual middleware carry distinct generic
# parameters (e.g. ToolCallLimitMiddleware specialises the state type), which
# would otherwise widen the list to ``list[object]`` and break ``create_agent``'s
# ``middleware`` argument. ``Any`` in the (invariant) generic positions lets each
# concrete middleware satisfy the element type.
MIDDLEWARE_STACK: list[AgentMiddleware[Any, Any, Any]] = [
    hitl_middleware,
    tool_call_limit_middleware,
    pii_email_middleware,
]

__all__ = [
    "MIDDLEWARE_STACK",
    "hitl_middleware",
    "pii_email_middleware",
    "tool_call_limit_middleware",
]
