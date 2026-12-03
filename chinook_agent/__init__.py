"""Chinook Support Agent — a privacy-scoped customer-support agent.

Implementation of ADR 0001 (``docs/adr/0001-chinook-support-agent.md``). The
package is intentionally split so each ADR decision lives in one module:

- ``agent``      — ``create_agent()`` assembly: model + tools + middleware + prompt (D2, D3)
- ``context``    — runtime-context schema carrying ``customer_id`` (D5)
- ``tools``      — the five tools, each SQL-scoped to the session customer (D4, D5)
- ``middleware`` — HITL, tool-call limit, PII redaction (D7)
- ``prompts``    — the production system prompt
- ``recommend``  — embedding index + semantic search (D8)
- ``db``         — connection, disposable-copy + reset helpers (D6)
- ``evals``      — the eval dataset (source of truth) + JSONL/LangSmith helpers (D9)

Submodules are not imported here on purpose: importing :mod:`chinook_agent`
stays cheap and side-effect free (no model/DB/network access at import time).
"""

__version__ = "0.1.0"
