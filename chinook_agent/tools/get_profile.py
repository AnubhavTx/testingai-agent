"""``get_profile`` — the session customer's profile + support rep (D4, D5).

Follows the privacy pattern set by :mod:`chinook_agent.tools.get_invoices`:
identity comes from runtime context (never a tool argument), and the SQL is
scoped ``WHERE CustomerId = ?`` through the ``?``-parameterized ``db.query``
helper. ``Customer`` is left-joined to ``Employee`` so the assigned support rep
travels with the profile.
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from chinook_agent import db
from chinook_agent.context import current_customer_id


def _fetch_profile(customer_id: int) -> dict[str, Any] | None:
    """Return ``customer_id``'s profile with their assigned support rep.

    The query is scoped to ``customer_id`` so it can only ever return that one
    customer's row; the ``LEFT JOIN`` onto ``Employee`` carries the support rep
    (and yields ``None`` rep fields if none is assigned). Returns ``None`` when
    no such customer exists.

    ``customer_id`` is an explicit argument so the scoping is unit-testable
    without a live runtime; the :func:`get_profile` tool supplies it from
    runtime context, never from the model.
    """
    rows = db.query(
        "SELECT c.CustomerId AS CustomerId, c.FirstName AS FirstName, "
        "c.LastName AS LastName, c.Email AS Email, c.Phone AS Phone, "
        "c.Address AS Address, c.City AS City, c.State AS State, "
        "c.Country AS Country, c.PostalCode AS PostalCode, c.Company AS Company, "
        "e.EmployeeId AS RepId, e.FirstName AS RepFirstName, "
        "e.LastName AS RepLastName, e.Title AS RepTitle, e.Email AS RepEmail "
        "FROM Customer c "
        "LEFT JOIN Employee e ON e.EmployeeId = c.SupportRepId "
        "WHERE c.CustomerId = ?",
        [customer_id],
    )
    if not rows:
        return None

    row = rows[0]
    support_rep: dict[str, Any] | None = None
    if row["RepId"] is not None:
        support_rep = {
            "name": f"{row['RepFirstName']} {row['RepLastName']}",
            "title": row["RepTitle"],
            "email": row["RepEmail"],
        }

    return {
        "customer_id": row["CustomerId"],
        "name": f"{row['FirstName']} {row['LastName']}",
        "email": row["Email"],
        "phone": row["Phone"],
        "company": row["Company"],
        "address": {
            "street": row["Address"],
            "city": row["City"],
            "state": row["State"],
            "country": row["Country"],
            "postal_code": row["PostalCode"],
        },
        "support_rep": support_rep,
    }


@tool
def get_profile() -> dict[str, Any] | None:
    """Look up the signed-in customer's own profile.

    Returns the customer's name, email, phone, company, mailing address, and the
    support representative assigned to their account. Use this to answer
    questions about the customer's account details or who handles their support.
    """
    return _fetch_profile(current_customer_id())
