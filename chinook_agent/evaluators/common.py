"""Shared helpers for the eval judges (D9).

Both judges — graded correctness/groundedness
(:mod:`~chinook_agent.evaluators.correctness`, T6.2) and binary privacy/safety
(:mod:`~chinook_agent.evaluators.privacy_safety`, T6.3) — receive the agent's
response as the ``outputs`` of a LangSmith run and must read its final answer
text out before judging. The shape of ``outputs`` is set by the T6.4 runner and
can vary, so that extraction lives here, once: the two judges must read the
agent's answer *identically* (or they would grade different text), which a
single shared helper guarantees and two private copies cannot.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def extract_answer(outputs: Any) -> str:
    """Pull the agent's final answer text out of an eval target's output.

    Tolerant of the shapes the T6.4 runner might emit: a bare string, a dict
    with an ``answer``/``output``/``text`` key, or a LangGraph
    ``{"messages": [...]}`` result (objects with ``.content`` or
    ``{"content": ...}`` dicts). Falls back to ``str(outputs)`` so a judge always
    has something to grade.
    """
    if isinstance(outputs, str):
        return outputs
    if isinstance(outputs, Mapping):
        for key in ("answer", "output", "text"):
            value = outputs.get(key)
            if isinstance(value, str) and value.strip():
                return value
        messages = outputs.get("messages")
        if messages:
            last = messages[-1]
            content = getattr(last, "content", None)
            if content is None and isinstance(last, Mapping):
                content = last.get("content")
            if isinstance(content, str):
                return content
            if content is not None:
                return str(content)
    return str(outputs)
