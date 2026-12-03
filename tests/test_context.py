"""Tests for the runtime-context identity accessor (T2.2 / D5).

Locks the trust-core acceptance: ``customer_id`` is reachable from runtime
context (not tool arguments), and the accessor fails closed when identity was
not injected. The runtime-context tests drive the real ``get_runtime()`` path
by setting the langgraph config contextvar directly — no model / graph run.
"""

import pytest
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.runtime import CONF, CONFIG_KEY_RUNTIME, Runtime

from chinook_agent.context import (
    ChinookContext,
    current_customer_id,
    require_customer_id,
)


def _runtime_config(context: ChinookContext) -> dict:
    """A langgraph config carrying a Runtime, as get_runtime() expects."""
    return {CONF: {CONFIG_KEY_RUNTIME: Runtime(context=context)}}


def test_require_customer_id_returns_injected_value():
    assert require_customer_id(ChinookContext(customer_id=23)) == 23


def test_require_customer_id_fails_closed_when_absent():
    with pytest.raises(PermissionError):
        require_customer_id(ChinookContext())  # customer_id defaults to None
    with pytest.raises(PermissionError):
        require_customer_id(None)


def test_current_customer_id_reads_from_runtime_context():
    token = var_child_runnable_config.set(_runtime_config(ChinookContext(customer_id=42)))
    try:
        assert current_customer_id() == 42
    finally:
        var_child_runnable_config.reset(token)


def test_current_customer_id_fails_closed_without_identity():
    token = var_child_runnable_config.set(_runtime_config(ChinookContext()))
    try:
        with pytest.raises(PermissionError):
            current_customer_id()
    finally:
        var_child_runnable_config.reset(token)
