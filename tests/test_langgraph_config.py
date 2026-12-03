"""Tests for the LangGraph Studio entrypoint (T2.5 / D2, D15).

The interactive smoke test (chat in Studio, trace in LangSmith EU) is manual;
these lock the static contract so the entrypoint can't silently rot: the config
is valid JSON with a graph declared, and the spec resolves to a compiled graph
(the standard module-variable entrypoint).
"""

import importlib
import json
from pathlib import Path

from langgraph.graph.state import CompiledStateGraph

REPO_ROOT = Path(__file__).resolve().parents[1]
LANGGRAPH_JSON = REPO_ROOT / "langgraph.json"


def _graph_specs() -> dict[str, str]:
    return json.loads(LANGGRAPH_JSON.read_text())["graphs"]


def _resolve(spec: str) -> object:
    path, attr = spec.split(":")  # "./chinook_agent/agent.py:graph"
    module_name = path.lstrip("./").removesuffix(".py").replace("/", ".")
    return getattr(importlib.import_module(module_name), attr)


def test_langgraph_json_declares_a_graph():
    assert LANGGRAPH_JSON.exists()
    assert _graph_specs(), "no graphs declared in langgraph.json"


def test_production_graph_is_the_default_first_entry():
    # Studio loads the first entry by default; production must stay the default
    # surface (D15) even with the demo matrix graphs registered alongside it.
    first = next(iter(_graph_specs().values()))
    assert first == "./chinook_agent/agent.py:graph"


def test_every_declared_entrypoint_resolves_to_a_compiled_graph():
    # Covers the production graph and every demo matrix graph so no entry can
    # silently rot.
    for spec in _graph_specs().values():
        assert isinstance(_resolve(spec), CompiledStateGraph)


def test_demo_graphs_are_the_seven_non_default_matrix_cells():
    # The Studio demo graphs are the non-default cells of the D19
    # tools × middleware × model matrix: the four configs (production,
    # no-middleware, naive-middleware, naive) on each of Sonnet and Mistral, minus
    # the Sonnet production cell — which is the default agent.py:graph (``csa``) and
    # is not re-exposed. Each must map to a valid runner variant + a known model so
    # the live demo and the scored experiment never drift.
    from chinook_agent import eval_runner
    from chinook_agent.agent import MODEL as SONNET_MODEL
    from demo.graphs import DEMO_GRAPH_VARIANTS, MISTRAL_MODEL

    cells = set(DEMO_GRAPH_VARIANTS.values())  # (variant, model) pairs
    matrix = {"production", "no-middleware", "naive-middleware", "naive"}
    expected = {(variant, model) for model in (SONNET_MODEL, MISTRAL_MODEL) for variant in matrix}
    expected.discard((eval_runner.DEFAULT_VARIANT, SONNET_MODEL))  # = the default ``csa``
    assert cells == expected

    for variant, model in cells:
        assert variant in eval_runner.variant_names()
        assert model in (SONNET_MODEL, MISTRAL_MODEL)
    # the Sonnet production cell stays the default agent.py:graph, not re-exposed
    assert (eval_runner.DEFAULT_VARIANT, SONNET_MODEL) not in cells
