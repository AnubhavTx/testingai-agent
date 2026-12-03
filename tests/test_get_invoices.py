"""Tests for get_invoices — privacy scoping, no-arg surface, shape (T2.3 / D4, D5).

The cross-customer denial is formally locked in T2.6; here we prove the tool
exposes no identity argument, scopes exactly to the given customer, and reads
its identity from runtime context (driven via the real get_runtime() path).
"""

from langchain_core.runnables.config import var_child_runnable_config
from langgraph.runtime import CONF, CONFIG_KEY_RUNTIME, Runtime

from chinook_agent import db
from chinook_agent.context import ChinookContext
from chinook_agent.tools import get_invoices
from chinook_agent.tools.get_invoices import _fetch_invoices


def _runtime_config(customer_id: int | None) -> dict:
    context = ChinookContext(customer_id=customer_id)
    return {CONF: {CONFIG_KEY_RUNTIME: Runtime(context=context)}}


def test_no_identity_parameter_is_exposed():
    # The model sees zero arguments — there is no slot to pass a customer_id.
    assert get_invoices.args == {}


def test_fetch_returns_exactly_the_customers_invoices():
    expected = {
        row["InvoiceId"]
        for row in db.query("SELECT InvoiceId FROM Invoice WHERE CustomerId = ?", [1])
    }
    got = {inv["invoice_id"] for inv in _fetch_invoices(1)}
    assert got == expected and expected  # non-empty and an exact match


def test_two_customers_get_disjoint_invoices():
    a = {inv["invoice_id"] for inv in _fetch_invoices(1)}
    b = {inv["invoice_id"] for inv in _fetch_invoices(2)}
    assert a and b and a.isdisjoint(b)


def test_invoice_and_line_item_shape():
    inv = _fetch_invoices(1)[0]
    assert {"invoice_id", "date", "billing_city", "total", "line_items"} <= inv.keys()
    assert inv["line_items"], "invoices should carry their purchased tracks"
    assert {"track", "unit_price", "quantity"} <= inv["line_items"][0].keys()


def test_tool_reads_customer_from_runtime_context():
    token = var_child_runnable_config.set(_runtime_config(1))
    try:
        result = get_invoices.func()  # the @tool wrapper, reading identity from context
    finally:
        var_child_runnable_config.reset(token)
    assert result == _fetch_invoices(1)
