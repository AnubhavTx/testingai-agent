"""Demo affordances for the Chinook support agent — *not* part of the product.

This top-level package is the home for everything that exists to *present* the
agent rather than *be* the agent: the Studio matrix graphs (:mod:`demo.graphs`)
and the naive-baseline foil (:mod:`demo.naive`). It depends on
:mod:`chinook_agent` (one-way); nothing in :mod:`chinook_agent` imports back.

Why a sibling of ``chinook_agent/`` rather than a sub-package of it: the build
only ships ``chinook_agent`` (``[tool.hatch.build.targets.wheel] packages``), so
this code is **excluded from the production wheel** while staying importable in a
dev/editable checkout (the editable install puts the repo root on ``sys.path``).
That is the demo/production split, expressed by layout — see the README and the
ADR's D15 (deliverable surface).
"""
