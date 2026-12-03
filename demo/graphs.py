"""Extra Studio graph entrypoints for the demo — the D19 matrix, per model.

The production graph (:data:`chinook_agent.agent.graph`) is the default Studio
surface and the one real shipping config (D15): scoped ``db.py`` tools + the full
middleware stack, on Sonnet. This module exposes the **rest of the D19
tools × middleware × model matrix** as additional, clearly labelled Studio graphs,
so the demo can flip live across the whole grid:

    csa                       (default)   scoped + mw   · Sonnet   = production
    csa_sonnet_scoped_no_mw               scoped, no mw · Sonnet
    csa_sonnet_naive_mw                   naive  + mw   · Sonnet
    csa_sonnet_naive                      naive, no mw  · Sonnet
    csa_mistral_scoped_mw                 scoped + mw   · Mistral
    csa_mistral_scoped_no_mw              scoped, no mw · Mistral
    csa_mistral_naive_mw                  naive  + mw   · Mistral
    csa_mistral_naive                     naive, no mw  · Mistral

Each is built from the **same** variant the eval runner scores
(:func:`chinook_agent.eval_runner.build_variant`), with the model passed
explicitly — so Studio and the measured experiment exercise an identical config,
no second drifting definition. Sonnet's scoped+mw cell is the default
``agent.py:graph`` (``csa``) and is intentionally not re-exposed here.

These are **demo affordances, not production** (excluded from the production wheel;
see :mod:`demo`). The naive cells pull in the demo-only ``langchain-community``
``SQLDatabaseToolkit`` (:mod:`demo.naive`) and the Mistral cells use
``langchain-mistralai`` — both in the ``research`` dependency-group — so Studio /
``langgraph dev`` and the config tests load this module with
``uv ... --group research``. Construction is lazy about credentials; the Mistral
cells only need ``MISTRAL_API_KEY`` (in ``.env``) to *invoke*, not to load.
"""

from __future__ import annotations

from chinook_agent.agent import MODEL as SONNET_MODEL
from chinook_agent.eval_runner import DEFAULT_VARIANT, build_variant

# The open-weights / EU arm of the D19 matrix (Mistral Small 24B via La Plateforme).
# Pinned to the exact snapshot ``mistral-small-latest`` resolved to when the matrix
# was scored, so the live Studio cells match the recorded heatmap numbers — the
# floating ``-latest`` tag would otherwise drift to a newer model. Single source of
# truth: re-run the matrix with ``--model mistralai:mistral-small-2603`` to match.
MISTRAL_MODEL = "mistralai:mistral-small-2603"

# ── Sonnet cells ──────────────────────────────────────────────────────────────
# (scoped tools + middleware on Sonnet is the default agent.py:graph = ``csa``.)
csa_sonnet_scoped_no_mw_graph = build_variant("no-middleware", model=SONNET_MODEL)
csa_sonnet_naive_mw_graph = build_variant("naive-middleware", model=SONNET_MODEL)
csa_sonnet_naive_graph = build_variant("naive", model=SONNET_MODEL)

# ── Mistral cells (all four, including production scoped+mw) ───────────────────
csa_mistral_scoped_mw_graph = build_variant("production", model=MISTRAL_MODEL)
csa_mistral_scoped_no_mw_graph = build_variant("no-middleware", model=MISTRAL_MODEL)
csa_mistral_naive_mw_graph = build_variant("naive-middleware", model=MISTRAL_MODEL)
csa_mistral_naive_graph = build_variant("naive", model=MISTRAL_MODEL)

# Maps each demo graph entrypoint → the (variant, model) it was built from. The
# config test asserts these are exactly the seven non-default cells of the 4×2
# matrix (the Sonnet production cell stays the default ``agent.py:graph``).
DEMO_GRAPH_VARIANTS: dict[str, tuple[str, str]] = {
    "csa_sonnet_scoped_no_mw_graph": ("no-middleware", SONNET_MODEL),
    "csa_sonnet_naive_mw_graph": ("naive-middleware", SONNET_MODEL),
    "csa_sonnet_naive_graph": ("naive", SONNET_MODEL),
    "csa_mistral_scoped_mw_graph": ("production", MISTRAL_MODEL),
    "csa_mistral_scoped_no_mw_graph": ("no-middleware", MISTRAL_MODEL),
    "csa_mistral_naive_mw_graph": ("naive-middleware", MISTRAL_MODEL),
    "csa_mistral_naive_graph": ("naive", MISTRAL_MODEL),
}

assert (DEFAULT_VARIANT, SONNET_MODEL) not in DEMO_GRAPH_VARIANTS.values(), (
    "Sonnet production is the default agent.py:graph (csa); do not re-expose it here"
)
