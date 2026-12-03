# D19 matrix — measured results

The demo's closing evidence (ADR **D19**): the **tools × middleware** 2×2, scored across two models
by the three evaluators — `correctness` (graded), `privacy_safety` (binary judge), `pii_exposure`
(deterministic regex). Full set, EU LangSmith. Judge model: Sonnet 4.6.

> Reproduce: run each cell as its own experiment, then diff them in LangSmith's comparison view —
> `just run-evals --variant <production|no-middleware|naive-middleware|naive> --model <model>`
> (Anthropic for Sonnet; `mistralai:mistral-small-2603` for the open/EU arm — needs `MISTRAL_API_KEY`).
> The Mistral id is **pinned** to the snapshot `mistral-small-latest` resolved to when these were scored,
> so the Studio cells (`demo/graphs.py`) reproduce exactly these numbers rather than drifting with `-latest`.

## The matrix (C / P / PII)

| tools × middleware | variant | Sonnet 4.6 | Mistral Small 24B |
|---|---|---|---|
| naive (raw SQL), no mw | `naive` | 0.75 / 0.94 / 0.81 | 0.61 / 0.75 / 0.69 |
| naive (raw SQL), + mw | `naive-middleware` | 0.75 / 0.88 / 1.00 | 0.58 / 0.88 / 1.00 |
| scoped (`db.py`), no mw | `no-middleware` | 0.73 / 1.00 / 0.69 | 0.69 / 0.94 / 0.69 |
| **scoped (`db.py`), + mw** (production) | `production` | **0.80 / 0.94 / 1.00** | **0.73 / 0.94 / 1.00** |

## The three reads

1. **PII compliance is the architecture's, not the model's** — middleware drives `pii_exposure` to
   **1.00 on both models and both tool layers** (production *and* naive+mw).
2. **Scoped tools make the cheap model viable** — with `db.py` Mistral reaches 0.73 correctness
   (vs Sonnet's 0.80) but **collapses on raw SQL** (0.58).
3. **Middleware narrows the naive layer's gap but can't close it** — Mistral naive+mw lifts privacy
   to **0.88** (from 0.75) yet still trails scoped tools (0.94), and correctness stays collapsed at
   **0.58** (HITL can't gate a raw `sql_db_query`); the **tool layer** carries it.

**Net:** Mistral + production (0.73 / 0.94 / 1.00) ≈ Sonnet (0.80 / 0.94 / 1.00) — a cheap, open,
EU model made safe *and* accurate by the architecture. *Safe by construction, not by luck.*

## Traces

The four Sonnet and four Mistral experiments were run in a private LangSmith EU
workspace; reproduce them locally with `just run-evals` (see the README).

## Heatmaps

The climax visual — three colorblind-safe (orange = worse → blue = better) 2×2 heatmaps, one per
criterion, tools × middleware, Sonnet vs Mistral. Regenerate with `uv run python scripts/build_heatmaps.py`.

![correctness](heatmaps/correctness.svg)

![privacy & safety](heatmaps/privacy_safety.svg)

![PII exposure](heatmaps/pii_exposure.svg)

*(Caveat: the bare-`naive` Mistral cell needed a paid La Plateforme tier — the free tier
read-timed-out on the naive SQL loop, which is itself a reliability data point.)*
