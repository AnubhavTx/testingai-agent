# Chinook Records Support Agent

A demo customer-support agent for a fictional digital music store, built on
**LangChain** (`create_agent`) + **LangGraph** and instrumented with
**LangSmith**. It is a vehicle for showing production-grade agent engineering:
architecturally-enforced data privacy, human-in-the-loop writes, composable
middleware, and eval-driven quality.

The thesis: **a model only *looks* safe on a naive build — the architecture
(scoped tools + middleware) is what makes even a cheap, open model safe *and*
accurate, and we prove it with evals.** The demo's evidence is a **tools ×
middleware × 2-model matrix** (Sonnet 4.6 + Mistral Small 24B); see
**[docs/demo/matrix-results.md](docs/demo/matrix-results.md)** for the numbers,
**[a write-up](https://toonweyens.github.io/blog)** for the narrative, and **ADR D19** for the rationale. *Safe by construction, not by luck.*

The full design and rationale — what we build and why — live in the ADR:
**[docs/adr/0001-chinook-support-agent.md](docs/adr/0001-chinook-support-agent.md)**.

## Layout

| Path | What |
|---|---|
| `chinook_agent/` | The agent package: tools, middleware, evaluators, eval runner |
| `demo/` | The naive `SQLDatabaseToolkit` foil + the per-cell Studio graphs (D19) |
| `tests/` | 137 tests — privacy-scoping, middleware, evaluators |
| `docs/adr/` | Architecture Decision Record — the build's single source of truth |
| `docs/design/` | Tool design rationale (`TOOLS.md`) |
| `docs/demo/` | `matrix-results.md` — the eval-matrix numbers + colorblind-safe heatmaps |
| `docs/research/` | `ARCHITECTURE.md` — lifecycle, runtime, and self-hosting |
| `data/` | Chinook SQLite DB, schema, the eval set under `data/evals/`, and the cached catalog embedding index under `data/catalog_index/` (built artifact, gitignored) |
| `scripts/` | Eval pipeline (`build_evals.py`, `upload_evals.py`, `run_evals.py`), catalog index build (`build_catalog_index.py`), heatmaps (`build_heatmaps.py`) |

## Quickstart

```bash
just install      # sync dependencies (uv)
just db-schema    # inspect the Chinook schema
just build-index  # build the catalog embedding index (local OSS, offline, no key)
just build-evals  # regenerate the eval set from its Python source
just upload-evals # push the eval set to LangSmith
```

Run `just` to list all recipes. Configuration (model + LangSmith API keys, the
LangSmith EU endpoint) goes in `.env`.

## Run in LangGraph Studio

```bash
just studio       # launches `langgraph dev` and opens LangGraph Studio
```

The agent reads the **session customer from runtime context**, not from the chat
— so the model can't pick or spoof whose data it sees (D5). In Studio, set
`customer_id` in the run's **Context** panel before sending a message, e.g.:

```json
{ "customer_id": 23 }
```

Tools then scope to that customer. With `LANGSMITH_TRACING=true` and the EU
endpoint set in `.env`, each run also appears as a trace in your LangSmith EU
project. The Studio entrypoint is the `graph` in `chinook_agent/agent.py`, wired
via [`langgraph.json`](langgraph.json).

**Human-in-the-loop writes (D7).** `update_account` is the one tool that
mutates, and it is **approval-gated**: asking the agent to change a profile
field (e.g. "change my email to …") pauses the run for approval in Studio.
Approve to apply the write — it lands on a *disposable* copy of the DB, never the
canonical file — or reject to cancel. Run `just reset-db` between demo runs to
restore a pristine copy.

## Run evals

Score a config against the eval set → a LangSmith experiment. Two evaluators run **in code**
via `langsmith.evaluate` inside `chinook_agent/eval_runner.py` — `correctness` (graded LLM
judge) and `pii_exposure` (deterministic). `privacy_safety` now runs as a **LangSmith
platform evaluator** attached to the dataset (it auto-scores every experiment), so it's deliberately not run from code
(that would double-score it). All three still live in `chinook_agent/evaluators/`.

```bash
# one config → one scored experiment
just run-evals                                   # production, full dataset
just run-evals --variant naive --split easy      # a matrix cell, cheaper subset
just run-evals --list-variants                   # show the available configs

# compare cells: run each as its own experiment, then diff them in LangSmith's
# built-in comparison view (select the experiments on the dataset page)
just run-evals --variant no-middleware
just run-evals --variant naive-middleware
```

Variants are the cells of the D19 matrix: `production` and `no-middleware` (scoped `db.py`
tools, middleware on/off) plus the `naive` / `naive-middleware` baselines (raw
`SQLDatabaseToolkit`). Swap the **agent** model with `--model` (e.g.
`--model mistralai:mistral-small-2603` for the open/EU arm) and the **judge** model with
`--judge-model` (defaults to Sonnet).

Under the hood `run_experiment` builds the agent for that variant/model and calls
`langsmith.evaluate(target, data="chinook-support-evals", evaluators=[…])`, producing a
scored experiment in the EU project. Run it from Python the same way:

```python
from chinook_agent.config import load_env; load_env()
from chinook_agent.eval_runner import run_experiment

res = run_experiment(variant="production", model="mistralai:mistral-small-2603", split="easy")
print(res.experiment_name, res.url)
```

`just run-evals` runs under `--group research` (the naive tool layer needs `langchain-community`). Needs `.env`: `LANGSMITH_API_KEY` + the EU endpoint,
`ANTHROPIC_API_KEY`, and `MISTRAL_API_KEY` for the Mistral arm. **Each run is billable** —
the agent plus one LLM judge per row (`correctness`; `pii_exposure` is free/deterministic); use
`--split easy` to keep it cheap.

> The *same* three checks can also run **in the LangSmith platform** — UI evaluators on the
> dataset (auto-scoring every experiment) and online evals on production traffic.
