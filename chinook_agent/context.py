"""Runtime-context schema — the trust core (D5).

Defines the LangGraph **runtime context** that carries the authenticated
``customer_id``. The application injects it at invoke time (modeled on a
resolved session token); tools read identity from here. It is deliberately
**not** part of the agent state or any tool's arguments, so the model can
neither read nor spoof it — the privacy guarantee is architectural, not a
prompt instruction.

Passing identity at invoke time::

    agent.invoke({"messages": [...]}, context={"customer_id": 23})

In LangGraph Studio, set ``customer_id`` in the run's context panel. Tools
obtain it via :func:`current_customer_id`, which fails closed if it is missing.
"""

from __future__ import annotations

from dataclasses import dataclass

from langgraph.runtime import get_runtime


@dataclass
class ChinookContext:
    """Authenticated session identity for a single agent run (D5).

    Defaults to ``None`` so the graph can still be constructed and inspected
    without an identity; tools then fail closed (see :func:`current_customer_id`)
    rather than returning unscoped data.
    """

    customer_id: int | None = None


def require_customer_id(context: ChinookContext | None) -> int:
    """Validate that ``context`` carries an identity and return it.

    Split out from :func:`current_customer_id` so the fail-closed rule is unit
    testable without a live graph runtime. Raises :class:`PermissionError` when
    no identity is present — the agent must never read customer data without a
    bound ``customer_id`` (D5).
    """
    customer_id = context.customer_id if context is not None else None
    if customer_id is None:
        raise PermissionError(
            "No customer_id in runtime context — the application must inject the "
            "session identity before the agent reads customer data (D5)."
        )
    return customer_id


def current_customer_id() -> int:
    """Return the session ``customer_id`` from runtime context, or fail closed.

    Call from inside a tool. The value comes from the runtime context the
    application injected at invoke time — never from a tool argument — so the
    model cannot choose or spoof whose data is read.
    """
    return require_customer_id(get_runtime(ChinookContext).context)
