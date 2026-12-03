"""``get_invoices`` — the session customer's purchase history (D4, D5).

The first real tool, and the template every later data tool copies: identity
comes from runtime context (never a tool argument), and the SQL is scoped
``WHERE CustomerId = ?`` through the ``?``-parameterized ``db.query`` helper.
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from chinook_agent import db
from chinook_agent.context import current_customer_id


def _fetch_invoices(customer_id: int) -> list[dict[str, Any]]:
    """Return ``customer_id``'s invoices (newest first), each with its line items.

    Both queries are scoped to ``customer_id`` — the line items are filtered
    through their parent invoice's ``CustomerId``, so a returned row can never
    belong to another customer even via the join.

    ``customer_id`` is an explicit argument so the scoping is unit-testable
    without a live runtime; the :func:`get_invoices` tool supplies it from
    runtime context, never from the model.
    """
    invoices = db.query(
        "SELECT InvoiceId, InvoiceDate, BillingCity, BillingCountry, Total "
        "FROM Invoice WHERE CustomerId = ? ORDER BY InvoiceDate DESC",
        [customer_id],
    )
    lines = db.query(
        "SELECT il.InvoiceId AS InvoiceId, t.Name AS Track, "
        "il.UnitPrice AS UnitPrice, il.Quantity AS Quantity "
        "FROM InvoiceLine il "
        "JOIN Invoice i ON i.InvoiceId = il.InvoiceId "
        "JOIN Track t ON t.TrackId = il.TrackId "
        "WHERE i.CustomerId = ? "
        "ORDER BY il.InvoiceLineId",
        [customer_id],
    )

    line_items: dict[int, list[dict[str, Any]]] = {}
    for ln in lines:
        line_items.setdefault(ln["InvoiceId"], []).append(
            {"track": ln["Track"], "unit_price": ln["UnitPrice"], "quantity": ln["Quantity"]}
        )

    return [
        {
            "invoice_id": inv["InvoiceId"],
            "date": inv["InvoiceDate"],
            "billing_city": inv["BillingCity"],
            "billing_country": inv["BillingCountry"],
            "total": inv["Total"],
            "line_items": line_items.get(inv["InvoiceId"], []),
        }
        for inv in invoices
    ]


@tool
def get_invoices() -> list[dict[str, Any]]:
    """Look up the signed-in customer's own invoices.

    Returns each invoice's date, billing city/country, total, and the tracks
    purchased (line items). Use this to answer questions about the customer's
    purchase history, past orders, or how much they have spent.
    """
    return _fetch_invoices(current_customer_id())
