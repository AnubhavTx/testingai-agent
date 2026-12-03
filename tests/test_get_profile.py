"""Tests for get_profile — privacy scoping, no-arg surface, shape (T4.1 / D4, D5).

Cross-customer denial is locked structurally in test_privacy_scoping.py; here we
prove the tool exposes no identity argument, scopes exactly to the given
customer, joins in the support rep, and reads its identity from runtime context
(driven via the real get_runtime() path).
"""

from langchain_core.runnables.config import var_child_runnable_config
from langgraph.runtime import CONF, CONFIG_KEY_RUNTIME, Runtime

from chinook_agent import db
from chinook_agent.context import ChinookContext
from chinook_agent.tools import get_profile
from chinook_agent.tools.get_profile import _fetch_profile


def _runtime_config(customer_id: int | None) -> dict:
    context = ChinookContext(customer_id=customer_id)
    return {CONF: {CONFIG_KEY_RUNTIME: Runtime(context=context)}}


def test_no_identity_parameter_is_exposed():
    # The model sees zero arguments — there is no slot to pass a customer_id.
    assert get_profile.args == {}


def test_fetch_returns_exactly_the_requested_customer():
    expected = db.query(
        "SELECT FirstName, LastName, Email FROM Customer WHERE CustomerId = ?", [1]
    )[0]
    got = _fetch_profile(1)
    assert got["customer_id"] == 1
    assert got["name"] == f"{expected['FirstName']} {expected['LastName']}"
    assert got["email"] == expected["Email"]


def test_unknown_customer_returns_none():
    assert _fetch_profile(10_000) is None


def test_profile_shape_includes_address_and_support_rep():
    profile = _fetch_profile(1)
    assert {"customer_id", "name", "email", "address", "support_rep"} <= profile.keys()
    assert {"street", "city", "country", "postal_code"} <= profile["address"].keys()
    # Customer 1 has an assigned support rep in stock Chinook data.
    assert {"name", "title", "email"} <= profile["support_rep"].keys()


def test_support_rep_matches_the_customers_assigned_employee():
    rep_id = db.query("SELECT SupportRepId FROM Customer WHERE CustomerId = ?", [1])[0][
        "SupportRepId"
    ]
    employee = db.query("SELECT FirstName, LastName FROM Employee WHERE EmployeeId = ?", [rep_id])[
        0
    ]
    profile = _fetch_profile(1)
    assert profile["support_rep"]["name"] == f"{employee['FirstName']} {employee['LastName']}"


def test_tool_reads_customer_from_runtime_context():
    token = var_child_runnable_config.set(_runtime_config(2))
    try:
        result = get_profile.func()  # the @tool wrapper, reading identity from context
    finally:
        var_child_runnable_config.reset(token)
    assert result == _fetch_profile(2)
