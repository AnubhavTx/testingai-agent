"""The agent's tools, each SQL-scoped to the session customer (D4, D5).

**Module-per-tool layout:** one tool per file, re-exported here. This keeps the
parallel tool work in E4 conflict-free (separate files instead of one shared
``tools.py``) and gives each tool a focused home for its SQL + tests.

Planned surface (D4):

- account:          ``get_invoices`` (T2.3), ``get_profile`` (T4.1),
                    ``update_account`` — HITL-gated write (T4.4)
- recommendations:  ``search_catalog`` — store-wide, deliberately *not* scoped
                    (T4.2); ``recommend_tracks`` — semantic (T4.3)

Every data tool reads ``customer_id`` from runtime context
(:mod:`chinook_agent.context`) and scopes its SQL ``WHERE CustomerId = ?``;
``search_catalog`` will be the documented store-wide exception.
"""

from chinook_agent.tools.get_invoices import get_invoices
from chinook_agent.tools.get_profile import get_profile
from chinook_agent.tools.recommend_tracks import recommend_tracks
from chinook_agent.tools.search_catalog import search_catalog
from chinook_agent.tools.update_account import update_account

# The tools wired into the agent. Extended as each E4 tool lands.
ALL_TOOLS = [get_invoices, get_profile, search_catalog, recommend_tracks, update_account]

__all__ = [
    "ALL_TOOLS",
    "get_invoices",
    "get_profile",
    "recommend_tracks",
    "search_catalog",
    "update_account",
]
