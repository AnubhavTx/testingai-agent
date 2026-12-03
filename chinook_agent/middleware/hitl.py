"""HITL write-gating middleware (T5.1, D7) — the trust beat.

Pauses the agent **before** the writing tool (``update_account``) executes, so a
human approves or rejects the change before anything is mutated: approve →
resume → the write lands on the disposable copy; reject → no write. The
pause/resume is a LangGraph interrupt (inherited free from ``create_agent`` on
the LangGraph runtime, D2); the application supplies persistence — Studio /
``langgraph dev`` do this automatically, and tests pass a checkpointer.

Only ``update_account`` is gated; the read tools run without interruption.
"""

from langchain.agents.middleware import HumanInTheLoopMiddleware

# `True` allows the full decision set (approve / edit / reject / respond); the
# demo uses approve and reject. Read tools are intentionally absent — they need
# no approval. The description_prefix tells the reviewer exactly what to enter in
# Studio's resume box (Studio shows this text but not clickable buttons at these
# versions — see docs/friction-log.md), so the approve/reject command is never a
# guess.
hitl_middleware = HumanInTheLoopMiddleware(
    interrupt_on={"update_account": True},
    description_prefix=(
        "This will modify the customer's account and requires approval. "
        'In the resume box, enter {"decisions": [{"type": "approve"}]} to apply, '
        'or {"decisions": [{"type": "reject"}]} to cancel.'
    ),
)
