"""Tool-call limit middleware (T5.2, D7) — the cost / runaway guard.

Two caps, defense-in-depth — each catches what the other misses:

* ``run_limit`` (per invocation) bounds a *burst* — a misbehaving loop (e.g. the
  model retrying a tool forever) inside a single turn. It resets every turn.
* ``thread_limit`` (per thread, persisted across turns) bounds the *cumulative*
  total over a whole conversation — the lifetime cost a per-turn cap can't see,
  since ``run_limit`` resets each turn and would never notice a steady drip of
  calls across many turns.

This is a LangChain v1 built-in (``ToolCallLimitMiddleware``) — "middleware over
bespoke glue" (D7): the guard is configuration, not hand-written control flow.
Pairing both limits mirrors the middleware's own documented usage.

``exit_behavior="continue"`` is the deliberate choice: once the cap is hit the
over-limit tool calls are *blocked* (a ``ToolMessage`` tells the model the limit
was reached) but the run continues so the model can still respond to the
customer. This stops further tool calls cleanly with no crash — unlike
``"error"`` (raises) or ``"end"`` (which raises ``NotImplementedError`` when
several tool calls are pending in parallel). Cleanly degrading beats failing the
turn for a support agent.
"""

from langchain.agents.middleware import ToolCallLimitMiddleware

# Per-run (per-turn) cap. The agent has five tools and a normal turn uses one or
# two, so 10 leaves generous headroom for legitimate multi-tool answers while
# still bounding a runaway loop within the turn.
TOOL_CALL_RUN_LIMIT = 10

# Per-thread (whole-conversation) cap. Persisted across turns, so it ceilings the
# cumulative tool spend a healthy-but-long chat can rack up — the gap a per-turn
# cap leaves open. Set to 2x the run cap: a few full-headroom turns are fine, but
# a conversation that keeps maxing out tools eventually trips. (The middleware
# requires run_limit <= thread_limit.)
TOOL_CALL_THREAD_LIMIT = 20

tool_call_limit_middleware = ToolCallLimitMiddleware(
    run_limit=TOOL_CALL_RUN_LIMIT,
    thread_limit=TOOL_CALL_THREAD_LIMIT,
    exit_behavior="continue",
)
