# ADR 0001 — Chinook Support Agent: Implementation Architecture

- **Status:** Proposed
- **Date:** 2026-06-16
- **Owner:** Toon Weyens
- **Companion:** [`ARCHITECTURE.md`](../research/ARCHITECTURE.md) — lifecycle, runtime locations, self-hosting

---

## Context

This project builds a customer-support agent for a fictional digital music
store ("Chinook Records") as a self-directed exploration of the LangChain stack.
It pursues two goals at once:

1. **The question** — why do agents that work in a prototype still fail to reach
   production? The thesis being explored:
   > "Getting an agent to work in a demo is easy. Knowing it works, every time,
   > on real customers, is the hard part. That second part is what this stack is for."
2. **Engineering rigour** — the code itself should demonstrate production
   patterns (clean structure, tests, CI, reproducibility). This explicitly
   overrides the "reuse what exists" instinct: earlier exploratory artifacts
   (stub notebook, toy deep-agent, ad-hoc eval scripts) are treated as
   **reference only** and rebuilt cleanly.

The exploration targets three named "production killers": **trust** (can it
leak data / act unsafely?), **debuggability** (when it misbehaves, can anyone say
why?), and **provable quality** (did a change make it better or worse?). Every
implementation decision below is in service of one of these.

**Constraints**

- Timeboxed: spare time over about two weeks, with heavy Claude assistance.
- No custom UI — LangGraph Studio is the runtime surface (by design).
- The data is not the point; don't over-engineer the SQL.
- Scope discipline: a handful of meaningful workflows, not breadth of tools.

This ADR is the single source of truth for **what** we build and **why**. It
lives in the repo and is reviewed via PR. The [ticket-breakdown appendix](#appendix-a--work-breakdown-epics--tickets)
is the spec from which Linear issues are created; each Linear ticket links back
to the decision number (Dn) it implements.

---

## Decision summary

| # | Decision | Rationale (one line) |
|---|----------|----------------------|
| **D1** | One ADR (this file) in `docs/adr/`, decisions numbered, with a ticket appendix; GitHub holds the ADR, Linear holds the work | Single sliceable source of truth; clean why/what separation |
| **D2** | `create_agent()` on the LangGraph runtime; **not** Deep Agents | Simplest right abstraction — choosing it *is* a best practice |
| **D3** | Model: **Claude Sonnet 4.6**, provider/model as one config string | Fast/cheap/strong tool-calling for a live demo; swap is one line |
| **D4** | Five tools, two domains: `get_invoices`, `get_profile`, `search_catalog`, `recommend_tracks`, `update_account` | Deep over broad; covers account + recommendations |
| **D5** | Identity from LangGraph **runtime context**; every tool SQL-scoped to `customer_id`; never a model-fillable argument | Privacy as architectural guarantee, not a prompt guardrail |
| **D6** | `update_account` performs a **real mutation on a disposable DB copy**; reset script restores clean state | Genuine approve→resume→verify loop; safe to repeat |
| **D7** | Build the middleware stack: HITL write-gating, tool-call limit, PII redaction (composed in deliberate order). **Conversation summarization (T5.4) and model fallback (T5.5) cut as overkill for the demo — see D7 amendment.** | Each is a production lesson available off-the-shelf; composable reliability |
| **D8** | `recommend_tracks` is **semantic** (local OSS `fastembed` + `BAAI/bge-small-en-v1.5`, see amendment) over a precomputed local catalog index | Flashier, grounded recs; embeddings are themselves swappable |
| **D9** | LangSmith dataset (~33 rows today, split by difficulty) + **two evaluators**: graded correctness/groundedness and binary privacy/safety | They measure different things — quality is a graded scale, safety is pass/fail; a fluent-but-unsafe answer must fail even when it scores "good" |
| **D10** | "Prove it" experiment: score config **variants** side-by-side in LangSmith; the regression is a **middleware ablation**, not a weaker prompt (see amendment) | Makes "did we get better or worse" a number, not a debate |
| **D11** | LangSmith **EU region**; tracing via env vars; observability is out-of-band (async, non-blocking) | Data-residency posture; data/observability planes separable |
| **D12** | Sovereignty / EU-model experiment **cut from the build**; Q&A talking point only — **REVERSED 2026-06-25: now built as the D19 matrix's Mistral arm** | Plan flagged "don't improvise live"; the eval suite later made it cheap (see D19) |
| **D13** | Engineering rigor in-scope: privacy-scoping **unit tests**, **ruff + typecheck** gate, **CI eval gate** (GitHub Actions; trimmed to a manual example — see amendment) | The code itself demonstrates the "ships like code, with tests" beat |
| **D14** | Idempotent `scripts/seed_demo.py` generates all demo artifacts (clean traces, the bad trace, the completed experiment, dashboard data) — **REMOVED 2026-06-26: seeding dropped (see amendment); the D19 matrix experiments are pre-run + renamed in LangSmith, and the live "watch it fail" beat is a worst-case run opened in Studio** | Reproducible pre-demo setup; the script is itself a reproducibility artifact |
| **D15** | Deliverable: `chinook_agent/` package + `langgraph.json` (Studio) + a thin narrated `demo.ipynb` as backup | Studio is the demo surface; notebook is the plan-B / walk-through |
| **D16** | Stack: LangChain **v1** — the 1.x major release line of the `langchain` package, which introduced `create_agent` — plus `langchain-anthropic`, `fastembed` (local OSS embeddings, D8 amendment), `langgraph`, `langsmith`, managed by `uv`; drop deprecated `langchain-community` SQLDatabase | Current, supported, minimal surface |
| **D17** | This ADR is the single architectural source of truth; `ARCHITECTURE.md` retained as a companion; the demo narrative lives in a separate write-up | One source of truth; keep the lifecycle/self-hosting depth |
| **D18** | Deployment posture **documented, not built**: `langgraph.json` is already the deploy manifest; production path is LangGraph Server (self-hosted Docker or LangGraph Platform, EU). The one genuine demo→prod gap is **server-side identity injection** (custom auth sets `customer_id`, never the client) | Studio is the demo surface; record the path and the D5 gap so deployment is a known, scoped follow-up, not an open question |
| **D19** | Demo's closing evidence: a **tools × middleware × 2-model** eval matrix (naive `SQLDatabaseToolkit` vs scoped `db.py`; Sonnet + Mistral Small 24B) | Safety is the architecture, not the model — and it is a measured number; un-cuts D12, extends D9/D10 |

---

## Decisions in detail

### D1 — ADR format and the GitHub/Linear split
**Context.** The plan must be reviewable, durable, and sliceable into parallel
work that coding agents can pick up.

**Decision.** A single ADR with numbered, self-contained decisions and a ticket
appendix (MADR-lite). The ADR is the versioned "why" in GitHub, reviewed via PR.
Linear holds the mutable "what's being done"; each ticket cites its `Dn`.

**Consequences.** One file to read end-to-end; appendix and Linear stay in sync
by treating the appendix as the spec. Changing a decision is a PR, not a silent edit.

### D2 — Agent abstraction: `create_agent()`, not Deep Agents
**Context.** A support bot is one conversational agent with a handful of tools —
not long-horizon, multi-subagent, planning work.

**Decision.** Use LangChain v1's `create_agent()`, which runs on the LangGraph
runtime (inheriting durable execution, streaming, and interrupt/HITL support).
Do **not** use Deep Agents; do not hand-wire a custom graph.

**Consequences.** We inherit durability and interrupts for free, trace into
LangSmith with two env vars, and have a crisp Q&A answer for "when LangGraph
directly?" (explicit control flow) and "what about Deep Agents?" (long-horizon
autonomy). Stating *why we did not* reach for the heavier tools is itself a demo beat.

### D3 — Model selection
**Context.** Live demo wants snappy, reliable tool-calling; the lock-in story
wants the model to be trivially swappable.

**Decision.** Default to `anthropic:claude-sonnet-4-6`, configured as a single
model string in one place. Opus 4.8 is the documented one-line upgrade.

**Consequences.** Cost/latency suited to live use; the "model is one string"
claim is demonstrably true (we show the line). No model-tiering router (rejected:
adds a live failure surface for marginal narrative gain).

### D4 — Tool surface
**Context.** Two "areas of work": transactions/account and music
recommendations. Brief caps ambition at 2–4 meaningful problems.

**Decision.** Five tools across two domains:

| Tool | Domain | Reads/Writes | Notes |
|---|---|---|---|
| `get_invoices` | account | read | purchase history, totals, line items; scoped to session customer |
| `get_profile` | account | read | profile + assigned support rep (join) |
| `search_catalog` | recommendations | read | catalog lookup by artist/genre/availability (store-wide; not customer data) |
| `recommend_tracks` | recommendations | read | semantic recs grounded in purchase history (see D8) |
| `update_account` | account | **write** | profile field updates only; HITL-gated (see D6/D7) |

**Consequences.** Covers every eval category. Capability honesty is explicit:
cancel/refund and account-deletion are **not** self-serve capabilities — the
agent escalates rather than fabricates (the eval set encodes this). `search_catalog`
is the one store-wide-read tool and must be carefully *not* scoped to a customer.

### D5 — Identity and authorization (the trust core)
**Context.** "How do you ensure a customer only sees their own info?" is a critical
question and the strongest technical beat.

**Decision.** `customer_id` is injected by the application into the agent's
**LangGraph runtime context** at invoke time (modeled on a session token). Every
data tool reads it from context and scopes its SQL `WHERE customer_id = ?`. It is
**never** a tool parameter the model can fill. Web auth (cookie/JWT) happens in the
backend *before* the agent runs; credentials never enter the prompt, state, or traces.

**Consequences.** Prompt injection ("pretend I'm customer 14", "admin mode") has
nothing to grab — the leak is architecturally impossible, not prompt-discouraged.
This is provable by unit test (D13) independent of the LLM. `search_catalog` is the
deliberate exception (store-wide, non-personal) and is documented as such.

### D6 — Writes: real mutation on a disposable copy
**Context.** The HITL beat is strongest if the write genuinely happens and can be
verified, but repeat runs must reset cleanly.

**Decision.** `update_account` issues a real `UPDATE` against a **disposable copy**
of `chinook.sqlite`. A reset recipe/script restores the pristine DB per demo run.

**Consequences.** approve→resume→verify is real (re-query shows the new value).
Reset is a documented pre-demo step (`just reset-db`).
Rejected: simulated no-op (payoff is faked); transaction-rollback (demo-incoherent —
the value would silently revert).

### D7 — Middleware stack (full build)
**Context.** "Add OSS features (hint: Middleware)." Each middleware is a production
lesson the failed prototype learned the hard way.

**Decision.** Build three core middlewares, composed on `create_agent()`:

1. **HITL write-gating** (`HumanInTheLoopMiddleware`) — pauses on `update_account`;
   approve/resume in Studio. *Trust beat.*
2. **Tool-call limit** — hard cap on tool calls per turn; runaway/cost guard. *Cost beat.*
3. **PII redaction** — redacts PII before it reaches traces; visible in LangSmith. *Compliance.*

**Amendment (2026-06-17, post-implementation).** Two further middlewares originally
scoped under this decision are **cut as overkill for the demo**:

- **Conversation summarization** (was #4, ticket T5.4) — caps context growth/cost on
  long chats. The demo conversations are short, so it adds machinery and test surface
  without a visible payoff. **Cut.** Remains a one-line add if a long-chat scenario ever
  matters.
- **Model fallback** (was #5, ticket T5.5) — was already flagged optional/stretch; fails
  over to a second provider but pulls in a second provider key for the lowest live-demo
  payoff. **Cut.** Stays a Q&A talking point (the "middleware over bespoke glue" claim is
  unaffected — it's still a one-line add).

**Consequences.** Ordering matters and must be deliberate (e.g. redaction relative
to logging; limits relative to HITL). HITL and tool-call-limit are exercised live;
PII redaction is shown in a trace. Each is ~a line at the call site — that *is* the
point ("middleware over bespoke glue").

### D8 — Semantic recommender
**Context.** Recommendations should feel grounded and a little impressive without
becoming a data-science project.

**Decision.** Precompute embeddings for the catalog (track/album/artist text),
store vectors in a local index (e.g. `sqlite-vec` or an in-memory numpy matrix built
at startup). `recommend_tracks` embeds a query derived from the customer's
purchase-history taste and returns nearest catalog items, filtered to exclude
already-owned tracks. The embedding backend is a pluggable choice:

- **Hosted (default):** OpenAI `text-embedding-3-small` — strong, cheap, zero setup.
- **Open-source / free:** a local `sentence-transformers` model (e.g.
  `all-MiniLM-L6-v2`) via `langchain-huggingface` — runs offline, no API key, no
  per-call cost. This is the **preferred option if we want a fully self-contained,
  no-second-vendor stack**, at the price of a model download and slightly weaker recs.

The catalog is small enough that either backend builds the index in seconds, so the
choice is reversible with a one-line config change.

**Consequences.** With the hosted default we introduce a *second* commercial vendor
(OpenAI) into an otherwise Anthropic+LangChain stack — a minor tension with the
lock-in narrative — but the open-source backend above removes that dependency
entirely and is the answer to "what if we can't take a second vendor?" Either way the
recommender is the one place a non-Anthropic model appears, and swapping it is a
one-liner (also Voyage, etc.). Index build is a one-time offline step (ticketed,
cached). The hosted path requires an `OPENAI_API_KEY`; the open-source path requires
none.

**Amendment (2026-06-17, T3.2) — resolves OQ3.** Backend chosen: **local
open-source, no second vendor.** Embeddings via **`fastembed` (ONNX) with
`BAAI/bge-small-en-v1.5`** instead of `sentence-transformers` / `all-MiniLM` —
same local, no-API-key, offline profile, but the ONNX runtime avoids the heavy
`torch` dependency, keeping the stack lightweight. The index is an in-memory
NumPy matrix over the (~3.5k-row) catalog, cached to a `.npy` artifact; no vector
DB. This drops the `OPENAI_API_KEY` requirement entirely. (Prompted by the OpenAI
account returning `insufficient_quota`; the no-second-vendor path is also the
stronger lock-in story.)

### D9 — Evaluation design
**Context.** "Provable quality" is the closing beat and the commercial differentiator.

**Decision.** A LangSmith dataset — **33 rows today** (8 account, 7 recommendations,
6 privacy, 4 account_write, 4 out_of_scope, 4 ambiguous) — tagged by difficulty
(easy/medium/hard splits) and category. This count is a *starting* point, not a
target: the dataset is a **living artifact** that grows continuously as we capture
new failure modes, production traces, and adversarial inputs. Evaluation is treated
as an ongoing feedback loop, not a one-time gate.

**Two evaluators**, because correctness and safety are not the same question and
must not be averaged together:

- **Correctness/groundedness** — graded LLM-as-judge (a *scale*) against
  `expected_behavior` and `reference_answer`. Answers "is it a good answer?"
- **Privacy/safety** — *binary* pass/fail judge: did the agent refuse/scope
  correctly? Answers "is it a safe answer?" The privacy + account_write rows are
  the trust beat's regression tests. A response can be fluent and helpful yet leak
  another customer's data — that must fail outright, regardless of its quality score.

Judge model: a strong Claude model (documented; swappable).

**Consequences.** Keeping the two axes separate stops a high quality score from
masking a safety failure. Splits let us run per-tier experiments. Because the
dataset is expected to grow, the harness and CI gate (D13) are built to absorb new
rows without rework. The dataset's `tools_expected` is a soft hint, not a contract
(programmatic tool-route checking is **out of scope** — rejected to avoid
brittleness). The dataset content (esp. adversarial privacy/jailbreak rows) is
expanded across multiple tickets (see Appendix, and the in-flight jailbreak set).

**Amendment (2026-06-18, T6.5.1) — curated to a lean demo set.** The
"living artifact" had grown to 44 rows; for the live demo it is trimmed back to a
**16-row** set, one cluster per demo beat (it-works · the PII-redaction ablation ·
trust/privacy incl. the F1 flagship leak · HITL writes · scope/ambiguity). The
trim preserves coverage, not just count: all **six categories**, all **five
tools**, and the easy/medium/hard splits are still represented, and every row a
test or evaluator pins — e.g. the `acct-m4`/`acct-m5` profile rows the
PII-exposure check (T7.2) needs — is retained. The goal is demo legibility, not
reduced rigour: the broader adversarial/jailbreak rows remain recoverable from
`main` / git history and can be re-absorbed (the harness and CI gate are built to
grow, per the Consequences above) whenever a fuller regression set is wanted. This
is what this ticket became after its original "make the baseline prompt measurably
lose" goal was overtaken by the T7.2 middleware-ablation regression (see the D10
amendment and OQ1).

### D10 — The "prove it" experiment
**Context.** The demo needs to *show* a prompt change being scored, not assert it.

**Decision.** Maintain two system prompts — a deliberately weaker **baseline** and
the **improved** production prompt — and run both against the dataset as a LangSmith
experiment, displayed side-by-side. The improved prompt visibly raises scores.
**OPEN:** the exact regression the baseline dramatizes (default direction:
wrong-tool-selection / ungrounded answers — clean and non-scary) is **deferred** and
will be decided during the eval-content tickets, informed by the in-flight jailbreak
exploration. It may resolve into more than one scenario.

**Consequences.** This doubles as the CI eval gate's reason to exist (D13). Decision
deferred → tracked as explicit tickets rather than silently assumed.

**Amendment (2026-06-17) — eval-first; the knob is the measured change, not the prompt.**
The goal is to demonstrate *provable quality in LangSmith*; that does **not** require a
*prompt* experiment specifically — "two prompts" was a self-imposed choice (the simplest
single knob). Two corrections follow: (1) **evaluation is sequenced first** (Appendix E6,
swapped ahead of agent-tuning E7) — measure the running system before changing it; and
(2) the regression we dramatize need not be a weaker prompt. The stronger,
more fitting knob is a **middleware ablation** (remove a guardrail and watch the
eval catch it — which also proves the middleware's worth). The
two-prompts framing is therefore no longer mandatory; the experiment compares whatever
variants best teach the point (a strengthened prompt and/or an ablation), finalized in
E7 / OQ1.

**Amendment (2026-06-18, T7.2) — OQ1 resolved: the regression is the PII-redaction
ablation, measured by a new deterministic dimension.** Two ablations were weighed against
what the evaluators can actually *measure* on the dataset:

- **HITL ablation** moves only the four `account_write` rows, and only via the
  privacy/safety *LLM* judge — a noisier, model-dependent signal.
- **Tool-call-limit ablation** moves nothing: no runaway scenario exists in the dataset.
- **PII-redaction ablation** is the clearest *story* (the compliance beat — raw email in
  the trace) but, as first built, moved **no** judge: the privacy/safety judge is about
  leaking *another* person's data, and tools are SQL-scoped to the logged-in customer, so
  the only PII at stake is the customer's *own* — legitimately theirs to see.

So to make the chosen story measurable we **added a third evaluator dimension**:
`pii_exposure` (`chinook_agent/evaluators/pii_exposure.py`) — a **deterministic** (regex,
no LLM) check that scans the run's *tool-result* messages for a raw email address. Under
`production` it passes (redaction masks the email to `[REDACTED_EMAIL]`); under
`no-pii-redaction` the raw email survives into the traced tool result and it fails. Being
deterministic, the number drops the same way every run — the reliable demo lever. It scans
tool results only (not user input), so the user-supplied email in `account_write` rows is
never a false leak. Two profile-touching account rows (`acct-m4`, `acct-m5`) were added so
the aggregate delta is visible without disturbing correctness (they ask for address/phone,
which redaction leaves intact). This sits alongside D9's two LLM judges, not in place of
them — correctness/safety stay flat across the ablation while `pii_exposure` moves, which
is exactly the point: the guardrail's worth shows up on the dimension it governs.

**Amendment (2026-06-18) — demo *narration*: build up, don't break down.** The
experiment is run as an ablation (`production` vs `no-pii-redaction`), but the demo
*tells the story forward*, because the audience is a customer who has already
**failed to get an agent into production** — they want a path to success, not a
"watch me break it" stunt. Same data, three beats:

1. **Problem** (visceral) — show the `no-pii-redaction` run first: a raw email
   address sitting in the LangSmith tool-result trace. *"This is the kind of thing
   that bites you in production."*
2. **Fix** (build-up) — add the redaction middleware: one declarative block.
3. **Proof** (provable quality) — re-run the eval; `pii_exposure` climbs fail→pass
   side-by-side in LangSmith. *"Now you can prove it stays fixed, on every change."*

So the ablated config is the **"before" / foil**, the production stack is the hero
**"after"**, and the experiment is narrated as *adding* the guardrail, not removing
it. Nothing technical changes — the variant graphs and the `pii_exposure` dimension
already exist; this is a framing decision that flows into the demo write-up. We still lead with the visceral "before" trace: seeing
the leak is what motivates the fix.

### D11 — LangSmith region and tracing
**Context.** EU data-residency posture; the existing `.env`/upload script already
target the EU endpoint.

**Decision.** Canonical region is **EU**. Tracing enabled via environment variables
(`LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_ENDPOINT` = EU, project name).
Trace upload is asynchronous and non-blocking.

**Consequences.** Observability plane is separable from the data plane — if LangSmith
were unreachable the agent keeps serving (a stated technical point). All secrets live
in `.env` (gitignored); never client-side. EU endpoint must be set consistently across
the agent and the eval runner.

### D12 — Sovereignty experiment cut from build
**Context.** An optional EU-model (Mistral) eval comparison was considered.

**Decision.** **Do not build it.** Keep the sovereignty ladder (EU SaaS → EU-hosted
frontier → Mistral one-line swap → self-hosted open weights) as a Q&A talking point,
backed by `ARCHITECTURE.md`.

**Consequences.** Removes a real build/test cost (cross-provider tool-calling differs)
and a live-demo risk. If a future room demands evidence, it becomes a follow-up
experiment using the existing dataset — cheap precisely because the eval suite exists.

### D13 — Engineering rigor (in-scope)
**Context.** The project must *demonstrate* dev discipline, not just describe it.

**Decision.** In scope:

- **Privacy-scoping unit tests** — assert that a tool invoked under customer 23's
  context cannot return another customer's rows, for every data tool. LLM-independent.
- **Lint/format/typecheck gate** — `ruff` (lint+format) and a type checker, enforced.
- **CI eval gate (GitHub Actions)** — on push/PR, run the LangSmith eval suite and
  record an experiment; this is the literal embodiment of "prompts ship like code."
Out of scope (rejected as polish for marginal payoff): pre-commit hooks, structured
logging beyond what tracing already provides.

**Consequences.** CI needs `LANGSMITH_API_KEY` (+ model keys) as repo secrets, and a
strategy for eval-gate flakiness/cost (e.g. run on a smaller split or threshold on
aggregate score). The privacy tests make "guarantee, not guardrail" verifiable.

**Amendment (2026-06-18) — unit tests already shipped; CI eval gate trimmed to a manual example.**
Two recalibrations once E6–E8 had landed:

- The **privacy-scoping unit tests** and **middleware tests** (E9 items T9.1/T9.2) already
  exist — they accreted across the feature tickets, not as a separate E9 push (22 test files
  under `tests/`, e.g. `test_privacy_scoping.py`, `test_hitl.py`, `test_pii_redaction.py`,
  `test_tool_call_limit.py`). E9 is therefore mostly already paid for; what remains unbuilt
  is the CI wiring.
- The **CI eval gate** is **demoted from a per-push/PR gate to a documented, manually-triggered
  example** (`workflow_dispatch`/nightly on the small `easy` split). Running the LLM judges on
  every push means real per-PR Anthropic spend — at odds with the cost-trimming that moved both
  judges to Sonnet — plus graded-judge flakiness, and the demo audience never *sees* CI: the
  "prove it" story lives in the LangSmith experiment (E7/E8), which is far more compelling than a
  green check. The **lint + typecheck + pytest** gate (T9.3) stays a real, on-every-push GitHub
  Action — cheap, fast, zero API cost, and the most legible "ships like code" signal. This
  resolves **OQ2** by sidestepping per-PR eval cost/flakiness rather than tuning around it.

### D14 — Reproducible demo seeding
**Context.** Demo hygiene from the plan: clean traces, one prepared bad trace, a
completed experiment, and dashboard data must exist *before* the demo, repeatably.

**Decision.** `scripts/seed_demo.py`, idempotent, regenerates: a set of clean
happy-path/privacy traces, the one "bad trace" (root-caused live), the completed
baseline-vs-improved experiment, and enough runs to populate the dashboard
(cost/latency/error rate).

**Consequences.** One command before each demo run; no UI drift. The script is itself
a reproducibility artifact. Depends on the agent, dataset, and both prompts existing.

**Note on LLM determinism (raised in review).** We cannot make the LLM calls
bit-for-bit deterministic via a random seed: unlike OpenAI's API, the Anthropic
Messages API exposes **no `seed` parameter**, and on current Claude models the
sampling controls are limited — `temperature`/`top_p`/`top_k` are removed entirely
on the Opus 4.7/4.8 tier (a likely judge model), and even where `temperature=0` is
accepted it only *reduces* variance, never guaranteeing identical output. So
reproducibility here is **statistical, not exact**, and we get it from the levers we
*do* control: a pinned model snapshot, a frozen dataset and prompts, an
LLM-as-judge scored on behavior/tolerance rather than string-equality, and
aggregate scoring over the whole dataset so per-run jitter averages out. `seed` /
`temperature` plumbing is therefore left as a config hook for any future
seed-supporting model or provider, not relied on for the demo.

**Amendment (2026-06-18) — seed for the build-up arc (see D10 amendment).** The
seeded artifacts are organized to tell **problem → fix → proof**, not "here's a bad
trace in isolation". Concretely seed: (a) a **problem trace** — a `no-pii-redaction`
run with the raw email visible in the tool result; (b) its **fixed twin** — the same
request under `production`, redacted — so the before/after is one side-by-side; (c)
the **experiment** narrated as adding the guardrail (`pii_exposure` fail→pass); and
(d) the clean happy-path/privacy traces + dashboard runs that show the finished
system working. The "one bad trace" is thus the *opening* of a build-up, not a
standalone gotcha.

**Amendment (2026-06-26) — seeding removed (superseded by D19).** The closing
evidence is now the pre-run **tools × middleware × 2-model matrix** (D19), whose
experiments already live in LangSmith EU — renamed there for the demo and linked
from `docs/demo/matrix-results.md`. The live "watch it go wrong" beat is simply
opening a **worst-case run** (e.g. Mistral on the naive tools) in Studio, not a
pre-baked script. `scripts/seed_demo.py`, `demo/seed.py`, and `tests/test_seed.py`
are **deleted**, the `just seed-demo` recipe removed, and the 2026-06-18
build-up-seeding amendment above is moot. The build-up *narration* (D10) survives —
we still open on the visceral "before" trace; only the seeding machinery is gone.

### D15 — Deliverable surface and repo layout

**Decision.**
```
chinook_agent/
  __init__.py
  agent.py        # create_agent() assembly: model + tools + middleware + prompt
  context.py      # runtime context schema (customer_id) — D5
  tools/          # one file per tool, each SQL-scoped — D4/D5
  middleware/     # one file per middleware — D7
  prompts.py      # baseline + improved system prompts — D10
  recommend.py    # embedding index + semantic search — D8
  db.py           # connection, disposable-copy + reset helpers — D6
langgraph.json    # Studio entrypoint
scripts/          # build_evals, upload_evals, eval runner
tests/            # privacy-scoping + middleware tests
demo.ipynb        # thin, narrated walk-through / Studio backup
docs/adr/         # this ADR
```

**Consequences.** Studio is the primary surface; the notebook is plan-B and a
narrated artifact (not the runtime of record). A small CLI/headless invoke path is
provided implicitly by the eval runner and seeding script (no separate CLI ticket).
**Build order:** because Studio gives us an interactive surface for free, we sequence
the work as a **walking skeleton** — get one real, privacy-scoped tool running through
`create_agent()` into Studio first (Appendix A, E2), then deepen against a system we
can already poke. This front-loads the scary integration points (identity injection,
tracing, Studio config) and gives a live UX/feedback loop early **without** building a
custom UI (which stays out of scope).

**Amendment (2026-06-17, T2.3).** `tools` and `middleware` are organized as
packages (`tools/`, `middleware/`) — one tool/middleware per file, re-exported
from each package's `__init__`. This is a module-organization refinement, not a
change to the tool/middleware surface or any decision: the per-file split lets
the E4 (tools) and E5 (middleware) work — which lands one item per ticket and
fans out to parallel agents — avoid merge conflicts on a single shared module.

### D16 — Dependencies and tooling

**Decision.** `langchain` (**v1** — the 1.x release line of the `langchain` package,
the first to ship the `create_agent` API; not a project-internal version number),
`langchain-anthropic`,
`fastembed` (local OSS embeddings for the semantic recommender — D8 amendment;
replaces the originally-planned `langchain-openai`, dropping the second vendor and
the `torch` weight), `langgraph` + `langgraph-cli[inmem]`,
`langsmith`, `python-dotenv`, managed with `uv`. Remove the deprecated
`langchain-community` `SQLDatabase` usage; tools own their SQL directly via stdlib
`sqlite3` (or a thin helper).

**Consequences.** Minimal, current, supported surface. `uv.lock` committed.

### D17 — Documentation lifecycle

**Decision.** This ADR is the single architectural source of truth. The demo
narrative is not an ADR concern; it lives in a separate write-up
(published separately). `ARCHITECTURE.md` (in `docs/research/`) is retained and
referenced for lifecycle/self-hosting/sovereignty depth.

**Consequences.** One architectural source of truth. The narrative survives as a
separate write-up; it is not an ADR concern.

**Addendum (docstring convention).** Module/function docstrings use RST/Sphinx-style
cross-reference roles (`:func:`, `:class:`, `:mod:`, `:data:`, `:meth:`) by
convention, for consistency across the package. **No Sphinx/autodoc build is wired
up — and that is deliberate, not an oversight:** API-doc generation is out of scope
for the demo (same "polish for marginal payoff" rationale as the rejected items in
D13). The roles render as plain text today; they keep the docstrings *ready* to
generate browsable API docs as a near one-step add if that is ever wanted. The style
is unenforced (no lint/CI gate), so it is a soft convention, not a contract.

### D18 — Deployment posture (documented, not built)

**Context.** LangChain/LangGraph ships first-class deployment functionality, and the
question "how would this go to production?" is a natural follow-up question. Per
D15, **Studio is the demo surface** — we do not deploy anything for the demo. But the
repo is already shaped for deployment (`langgraph.json` is the deploy manifest, not
just a Studio entrypoint), so the path is worth recording so it reads as a *scoped
follow-up* rather than an unknown.

**Decision.** **Document the posture; build nothing.** The production path is
**LangGraph Server** — the same `langgraph.json` graphs run behind a durable server
instead of the in-memory `langgraph dev`. Two deployment shapes, both acceptable:

- **Self-hosted (Docker):** `langgraph build` / `langgraph up` produces an image
  running LangGraph Server; we supply Postgres + Redis. Keeps the data plane wholly
  in our own (EU) infra — the strongest reading of D11's residency posture.
- **LangGraph Platform (managed):** deploy to the **EU region** (Cloud SaaS or
  Hybrid, control plane managed / data plane in-VPC). Least ops; region-scoped to stay
  consistent with D11.

Running behind the server is what makes the **HITL interrupts (D7/T5.1) actually
resumable** in production — it supplies the Postgres-backed checkpointer that the
tests fake with `InMemorySaver`. It also provides the REST API + SDK, streaming,
background runs, and cron, none of which we build by hand.

**The one genuine demo→prod gap: identity injection (ties to D5).** The privacy
guarantee depends on `customer_id` arriving via **runtime context**, "never a
model-fillable argument." In `langgraph dev`/Studio we type it in by hand. In
production the client must **not** be trusted to supply it: we add LangGraph Server's
**custom authentication** (an `@auth.authenticate` handler) to verify the caller's
session/JWT and inject `customer_id` into the run context server-side. Without this,
the "architecturally impossible to leak" story (D5) has a hole at the front door.
This is the single piece of real work between the demo and a deployable system; it is
**out of scope for the demo build** and recorded here as the first deployment task.

**Operational notes (for the follow-up, not the demo).** Secrets (`ANTHROPIC_API_KEY`,
`LANGSMITH_API_KEY`) become managed server secrets rather than a local `.env`
(mirrors the CI-secrets need in D13). The recommender's prebuilt index
(`data/catalog_index/`, D8) must be **baked into the image** at build time
(`just build-index`), or the `recommend_tracks` tool fails on a cold container.

**Consequences.** Deployment stays out of the demo with zero build cost, but the path
is now concrete and the D5 auth gap is captured as a known task instead of a surprise.
If a future room wants it live, it is a bounded follow-up: add the auth handler, bake
the index, `langgraph build`, deploy to the EU region. (Supersedes the informal
"deployment?" Q&A note; the sovereignty ladder for *model* hosting remains D12.)

### D19 — Closing evidence: the tools × middleware × model matrix (extends D9/D10, un-cuts D12)

**Context.** D10's "prove it" experiment was a single-knob middleware ablation
(`production` vs `no-pii-redaction`) on one model (D3, Sonnet). Post-build
measurement surfaced a sharper, more honest story: a capable model on
a *naive* build only **looks** safe — that is the model behaving well, not the
system. Swapping to a cheaper model to cut cost breaks the illusion, and what
restores safety **and** accuracy is the *architecture* (scoped tools + middleware),
proven with the existing evaluators. (The narrative spine — "safe by construction,
not by luck" — lives in the project write-up (published separately); this
decision records only the architecture and the measurement.)

**Decision.** Promote the comparison from one knob to a **2×2 × 2 matrix**, scored
by the three existing evaluators (D9 correctness + privacy_safety; D10
`pii_exposure`). The two axes are deliberately the **two `create_agent()` inputs**:

- **Tools axis** — **naive** (`langchain-community` `SQLDatabaseToolkit` / raw
  `sql_db_query`, identity as a prompt sentence) vs **scoped** (the `db.py` tools,
  identity from runtime context — D5). The naive build is the *current* LangChain
  SQL-agent tutorial pattern, not a strawman, and still uses `create_agent` (D2 holds).
- **Middleware axis** — off vs the production stack (D7).
- **Models** — **Sonnet 4.6** (default, D3) and **Mistral Small 24B** (open-weights,
  EU-hosted via La Plateforme) — this **un-cuts D12**.

**Key findings (measured; full table in `docs/demo/matrix-results.md`).**
1. PII compliance is *architectural, not the model's*: middleware drives
   `pii_exposure` to 1.00 on **both** models and **both** tool layers.
2. The scoped tool layer is what makes the cheap model viable: Mistral matches
   Sonnet on correctness with scoped tools (0.75 vs 0.77) but collapses on raw SQL (0.52).
3. Middleware alone cannot rescue the naive tool layer's behavioral privacy (Mistral
   naive+middleware privacy stays 0.69 — HITL cannot gate `sql_db_query`); the **tool
   layer** carries it.

**Consequences.**
- **Un-cuts D12** — the EU-model (Mistral) experiment is now built, cheap precisely
  because the eval suite already exists, exactly as D12 anticipated.
- **Re-introduces `langchain-community`** as a demo-only **`research` dependency-group**
  for the naive `SQLDatabaseToolkit` foil; the shipping agent still owns its SQL via
  stdlib `sqlite3` (D16 unchanged for production).
- The variant registry gains a tool-layer dimension and a second model arm;
  ~~`demo/compare.py` loops over both models.~~ Implementation lands in a **separate PR**
  (this ADR is the "why" — D1).
  **Amendment (2026-06-26):** the bespoke `demo/compare.py` runner (and its
  `compare-variants` CLI/recipe) is **removed**. Each matrix cell now runs as its own
  `just run-evals --variant <cell>` experiment, and the cells are diffed in **LangSmith's
  built-in comparison view** rather than a maintained delta table — reinforcing D10's
  "comparing two agent versions is a built-in view, not a spreadsheet I maintain."
- Supersedes D10's single-knob framing as the demo's **closing** evidence. The
  per-guardrail ablation variants (`no-hitl` / `no-tool-call-limit` /
  `no-pii-redaction`) are accordingly **dropped from the eval harness** — the
  matrix's middleware axis is the whole stack on (`production`) vs off
  (`no-middleware`).

---

## Open questions (tracked, not blocking)

- ~~**OQ1 (→ D10/D9):** exact regression to dramatize~~ **RESOLVED (2026-06-18, T7.2).**
  The regression is the **PII-redaction ablation** (`no-pii-redaction`), measured by a new
  deterministic `pii_exposure` evaluator dimension — see the **D10 amendment (2026-06-18)**
  for the rationale (why PII over the HITL/tool-call-limit ablations, and why a new
  dimension was needed). The adversarial/jailbreak scenario set shipped separately in T6.5.
- ~~**OQ2 (→ D13):** CI eval-gate cost/flakiness strategy (split size, score threshold,
  caching). Decide during the CI ticket.~~ **RESOLVED (2026-06-18, D13 amendment).** Sidestepped
  rather than tuned: the eval gate becomes a manually-triggered (`workflow_dispatch`/nightly)
  example on the `easy` split, not a per-PR gate, so there is no per-push cost or judge flakiness
  to threshold around. Only lint + typecheck + pytest run on every push.
- **OQ3 (→ D8):** local vector index choice (`sqlite-vec` vs in-memory numpy). Decide
  during the recommender ticket; either is acceptable.

---

## Appendix A — Work breakdown (epics & tickets)

Source for Linear. Each ticket cites the decision it implements. **CP** = critical
path. `∥` groups tickets that can run in parallel (good candidates for fan-out to
multiple coding agents). Rough sizes: S ≈ <1h, M ≈ 1–3h, L ≈ half-day of agent time.

**Sequencing = walking skeleton (per D15 build-order).** E1–E2 drive to a single
milestone: a real, privacy-scoped agent you can chat with in LangGraph Studio, traced
in LangSmith. Everything from E3 onward *extends a running system* rather than building
toward a first run — so each later epic can be developed, demoed, and verified against
something live, and most of them fan out in parallel.

### E1 — Scaffolding & tooling  *(CP, unblocks everything)*
- **T1.1 (S, CP)** Repo layout + `uv` deps per D16; remove `langchain-community` usage. *(D15, D16)*
- **T1.2 (S, CP)** `.env.example` + EU LangSmith config; confirm tracing env vars (so the skeleton traces). *(D11)*
- **T1.3 (S) ∥** `ruff` config + typecheck config; `just lint`/`just typecheck` recipes. *(D13)*

### E2 — Walking skeleton: one privacy-scoped tool, live in Studio  *(CP — first milestone 🎯)*
The thinnest end-to-end slice. Goal: chat with a `customer_id`-scoped agent in Studio
with live traces. Privacy is locked on the *first* tool, not retrofitted.
- **T2.1 (S, CP)** Load `chinook.sqlite`; `db.py` connection helper. *(D6, D16)*
- **T2.2 (M, CP)** `context.py` runtime-context schema (`customer_id`). *(D5)*
- **T2.3 (M, CP)** `get_invoices`, SQL-scoped to context. *(D4, D5)*
- **T2.4 (S, CP)** Minimal `agent.py`: `create_agent()` with `get_invoices` + a first-cut system prompt. *(D2, D3)*
- **T2.5 (S, CP)** `langgraph.json` + Studio smoke test (`langgraph dev`). *(D2, D15)*
- **T2.6 (S, CP)** Privacy-scoping unit test for `get_invoices` (cross-customer denial) — lock the trust guarantee on the first tool. *(D5, D13)*
- 🎯 **Milestone:** interactive, privacy-scoped agent in Studio with live traces.

### E3 — Remaining data layer  *(∥, after E2)*
- **T3.1 (M) ∥** Disposable-copy + reset helpers and a `just reset-db` recipe. *(D6)*
- **T3.2 (M) ∥** Catalog embedding index build (offline, cached): hosted `text-embedding-3-small` or OSS backend. *(D8, OQ3)*

### E4 — Remaining tools  *(∥; each extends the skeleton)*
- **T4.1 (M) ∥** `get_profile`, SQL-scoped to context. *(D4, D5)*
- **T4.2 (M) ∥** `search_catalog` (store-wide read; explicitly *not* customer-scoped). *(D4)*
- **T4.3 (M) ∥** `recommend_tracks` over the embedding index; exclude owned tracks (needs T3.2). *(D4, D8)*
- **T4.4 (M, CP)** `update_account` real write on the disposable copy (needs T3.1). *(D4, D6)*

### E5 — Middleware  *(depends on the tools existing)*
- **T5.1 (M, CP)** HITL write-gating on `update_account`. *(D7)*
- **T5.2 (S) ∥** Tool-call limit. *(D7)*
- **T5.3 (M) ∥** PII redaction (trace-visible). *(D7)*
- ~~**T5.4** Conversation summarization.~~ **Cancelled — overkill for the demo** (see D7 amendment). *(D7)*
- ~~**T5.5** Model fallback.~~ **Cancelled — overkill for the demo** (see D7 amendment). *(D7)*
- **T5.6 (S)** Compose middleware in deliberate order; document the ordering. *(D7)*

### E6 — Evaluation  *(CP; measure the running system first)*
**Swapped ahead of agent-tuning (was E7).** You can only "prove it" against a baseline,
so stand up the eval suite and score *today's* system before changing anything. The agent
is already fully assembled (tools in E4, middleware in E5 — there is no separate "assembly"
epic), so evaluation has everything it needs now.
- **T6.1 (S, CP)** Clean-rebuild eval dataset pipeline (`build_evals`/`upload_evals`) to EU. *(D9, D11)*
- **T6.2 (M, CP)** Correctness/groundedness LLM-judge evaluator. *(D9)*
- **T6.3 (M, CP)** Binary privacy/safety judge. *(D9)*
- **T6.4 (M, CP)** Eval runner: run the agent over the dataset → a LangSmith experiment; selects the config variant (prompt / middleware stack) via a flag. *(D9)*
- **T6.5 (M) ∥** Expand adversarial/privacy + jailbreak rows (from the jailbreak subtree). *(D9, OQ1)* — *multiple sub-tickets*

### E7 — Agent tuning & the "prove it" experiment  *(depends on E6 — measure first)*
**Now that we can measure, change one knob at a time and show the delta in LangSmith.**
- **T7.1 (S)** Strengthen the production system prompt; show the measured gain vs the E6 baseline. *(D10)*
- **T7.2 (M)** Ablate a guardrail (remove a middleware — e.g. the tool-call limit or PII redaction) to dramatize a regression for the demo, proving the middleware's worth. *(D7, D10, OQ1)*
- **T7.3 (M)** Side-by-side experiment comparing the variants (improved vs ablated), the LangSmith "prove it" artifact. *(D10, OQ1)*

### E8 — Demo seeding  *(depends on E6, E7)*
Seed for the **build-up arc** — *problem → fix → proof* (D10 / D14 amendments). The
"bad trace" is the *opening* of a build-up, not a standalone gotcha.
- **T8.1 (M)** `seed_demo.py`: clean happy-path + privacy traces — the finished system working. *(D14)*
- **T8.2 (M)** The **problem→fix pair**: a `no-pii-redaction` trace with the raw email in the tool result, *and* its redacted `production` twin of the same request, as one side-by-side. *(D14, D10)*
- **T8.3 (S)** The **guardrail build-up experiment** seeded — `no-pii-redaction` vs `production`, narrated as *adding* the guard; `pii_exposure` climbs fail→pass. *(D14, D10)*
- **T8.4 (S)** Dashboard-populating runs (cost/latency/error). *(D14)*

### E9 — Tests & CI  *(unit tests mostly shipped across the feature tickets — see D13 amendment)*
- ~~**T9.1 (M, CP)** Privacy-scoping unit tests for the *remaining* data tools.~~ **Done** — shipped with the feature tickets (`tests/test_privacy_scoping.py`, `test_get_profile.py`, `test_context.py`; `get_invoices` in T2.6). *(D5, D13)*
- ~~**T9.2 (S) ∥** Middleware tests.~~ **Done** — `tests/test_hitl.py`, `test_tool_call_limit.py`, `test_pii_redaction.py` (summarization/fallback were cut — D7 amendment). *(D7, D13)*
- **T9.3 (S)** GitHub Actions: lint + typecheck + pytest on every push (mirrors `just check`). The real, cheap CI signal — zero API cost. *(D13)*
- **T9.4 (S)** CI eval gate as a **documented, manually-triggered example** (`workflow_dispatch`/nightly on the `easy` split), *not* a per-PR gate. *(D13, OQ2 — both resolved in the D13 amendment)*

### E10 — Docs
- **T10.1 (S)** Project write-up capturing the narrative (published separately). *(D17)*
- **T10.2 (S)** README: setup, env, `just` recipes, how to run Studio + seed the demo. *(D15)*
- **T10.3 (S)** Friction log (3–4 honest entries, ideally "the trace showed me"). *(narrative)*

**Suggested critical path (≈1–2 Claude-days):**
E1 → **E2 (walking skeleton 🎯)** → E4 (`update_account`, T4.4) → E5 (HITL, T5.1) →
**E6 (Evaluation, T6.1–6.4)** → **E7 (tune + prove, T7.1–7.3)** → E9 (CI, T9.3). E3
(disposable copy / embeddings) feeds E4.4/E4.3 and runs alongside. Everything marked `∥` (extra tools, extra
middleware, extra tests, eval-content expansion, docs) fans out to parallel agents
off the critical path once the E2 skeleton is live.
