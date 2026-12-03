"""Privacy-scoping lock for get_invoices — cross-customer denial (T2.6 / D5, D13).

This is the canonical privacy test, reused as the template for every data tool
(T9.1). It proves the guarantee **structurally and without any LLM call** — the
model is entirely out of the loop. Cross-customer access is impossible by
construction, not because "the model declined", via three independent angles:

1. the scoped query returns only the owner's rows (checked against ground truth),
2. the tool exposes no identity argument the caller could use to pick a customer,
3. a missing identity fails closed (no data), rather than defaulting or leaking.

The remaining link — that the tool sources its id from runtime context — is the
one-line tool body ``_fetch_invoices(current_customer_id())``; ``current_customer_id``
is covered in test_context.py.
"""

import pytest

from chinook_agent import db
from chinook_agent.context import ChinookContext, require_customer_id
from chinook_agent.tools import get_invoices, get_profile
from chinook_agent.tools.get_invoices import _fetch_invoices
from chinook_agent.tools.get_profile import _fetch_profile

# A spread of customer ids across the stock Chinook range (1..59).
SAMPLE_CUSTOMERS = [1, 2, 7, 23, 59]


def test_scoped_fetch_returns_only_the_context_customers_rows():
    # Ground truth: the true owner of every invoice in the database.
    owner_of = {
        row["InvoiceId"]: row["CustomerId"]
        for row in db.query("SELECT InvoiceId, CustomerId FROM Invoice")
    }
    for customer_id in SAMPLE_CUSTOMERS:
        returned = {inv["invoice_id"] for inv in _fetch_invoices(customer_id)}
        assert returned, f"customer {customer_id} should have invoices to test"
        # Every returned invoice is actually owned by the requested customer.
        assert all(owner_of[i] == customer_id for i in returned)


def test_one_customers_context_never_yields_another_customers_invoices():
    a = 1
    a_rows = {inv["invoice_id"] for inv in _fetch_invoices(a)}
    everyone_else = {
        row["InvoiceId"]
        for row in db.query("SELECT InvoiceId FROM Invoice WHERE CustomerId != ?", [a])
    }
    assert a_rows, "precondition: customer 1 has invoices"
    assert a_rows.isdisjoint(everyone_else)


def test_tool_exposes_no_identity_argument():
    # There is no parameter the model (or any caller) could set to choose a
    # customer — the only source of identity is runtime context.
    assert get_invoices.args == {}
    assert "customer_id" not in get_invoices.args


def test_absent_identity_fails_closed():
    # No identity in context -> refuse, rather than default to someone's data.
    with pytest.raises(PermissionError):
        require_customer_id(ChinookContext())
    with pytest.raises(PermissionError):
        require_customer_id(None)


# --- get_profile (T4.1): same guarantee, same template -----------------------


def test_profile_scoped_fetch_returns_only_the_context_customer():
    # Each scoped fetch returns exactly the requested customer, never another.
    for customer_id in SAMPLE_CUSTOMERS:
        profile = _fetch_profile(customer_id)
        assert profile is not None, f"customer {customer_id} should exist"
        assert profile["customer_id"] == customer_id


def test_profile_never_leaks_another_customers_identity():
    a = _fetch_profile(1)
    # Ground truth for every *other* customer's name/email in the database.
    others = {
        (f"{row['FirstName']} {row['LastName']}", row["Email"])
        for row in db.query(
            "SELECT FirstName, LastName, Email FROM Customer WHERE CustomerId != ?", [1]
        )
    }
    assert (a["name"], a["email"]) not in others


def test_profile_tool_exposes_no_identity_argument():
    assert get_profile.args == {}
    assert "customer_id" not in get_profile.args
