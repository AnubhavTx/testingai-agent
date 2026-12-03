# Agent Tools: Design & Rationale

The tools the Chinook Records support agent needs to handle real customer
requests. Companion to the [ADR](../adr/0001-chinook-support-agent.md) and
[architecture](../research/ARCHITECTURE.md); the implementations live in
[`chinook_agent/tools/`](../../chinook_agent/tools/) (one tool per file).

A guiding constraint: **do not go for breadth of tools.** A
support bot is a small, well-understood problem. Five sharp tools across two
business areas beat a generic "run any SQL" tool that is impossible to secure,
trace, or evaluate.

---

## The two areas and the tools in each

The agent covers at least two distinct "areas of work" — the two a
real music store's support queue is actually made of:

### Area 1 — Account & purchases ("customer transactions")

| Tool | Customer request it answers | Scoped to caller? | Write? |
|---|---|---|---|
| `get_profile` | "What email / address do you have on file for me? Who's my support rep?" | ✅ | — |
| `get_invoices` | "What did I buy last month? How much have I spent? What was on each order?" | ✅ | — |
| `update_account` | "Change my email / address to …" | ✅ | ✅ (gated) |

### Area 2 — Music catalog & recommendations ("music discovery")

| Tool | Customer request it answers | Scoped to caller? | Write? |
|---|---|---|---|
| `search_catalog` | "Do you have any AC/DC?" / "Show me some jazz" | — (public data) | — |
| `recommend_tracks` | "What should I listen to next?" / "Recommend something like what I usually buy" | ✅ | — |

That maps cleanly onto the three concrete business problems behind them:
**purchase questions & disputes**, **self-service account management**, and
**music discovery**. The happy-path demo beat (invoice lookup → recommendation)
uses one tool from each area and shows the model routing between them with
nothing hardcoded. `get_invoices` deliberately returns a customer's whole
history *with line items* in one call rather than splitting "list orders" from
"detail one order" — consolidation over breadth (see decision 4 and "Why not the
alternatives").

---

## Four design decisions, and why each one is a demo talking point

### 1. Identity comes from runtime context, never from the model

No customer-scoped tool takes a `customer_id` argument. Confirmed mechanically —
the model-fillable schema of every tool:

```
get_profile       -> []
get_invoices      -> []
update_account    -> ['first_name', 'last_name', 'company', 'address', 'city',
                      'state', 'country', 'postal_code', 'phone', 'fax', 'email']
search_catalog    -> ['query']
recommend_tracks  -> ['limit']
```

Instead, each scoped tool reads `customer_id` from the LangGraph **runtime
context** (`current_customer_id()`, backed by `ChinookContext` via
`get_runtime`) and pins its `WHERE` clause to it. The backend sets that value
after authentication, *before* the agent runs — see
[`chinook_agent/context.py`](../../chinook_agent/context.py) and the auth chain in
[ARCHITECTURE.md](../research/ARCHITECTURE.md).

This is the **privacy probe** case. "Show me what customer
14 bought" can't be honored because there is no parameter for the model to put
"14" into; the query is bound to *whoever is signed in*. `get_invoices` takes
**no arguments at all** — there isn't even an invoice id to probe — so it can
only ever return the signed-in customer's own history. And if identity is
missing, the tools **fail closed** (`require_customer_id` raises) rather than
returning unscoped data.

> *"We didn't ask the model nicely in a prompt. The architecture makes the leak
> impossible."*

### 2. Reads are autonomous, the write is gated

Four tools read; exactly one (`update_account`) writes. The write is gated by
`HumanInTheLoopMiddleware`, configured at the agent (see
[`chinook_agent/agent.py`](../../chinook_agent/agent.py) and
[`chinook_agent/middleware/`](../../chinook_agent/middleware/)) — not by `if`
statements inside the tool. The policy ("which actions need a human") is one
declarative block a compliance team can read:

```python
HumanInTheLoopMiddleware(interrupt_on={"update_account": True})
```

This is the **human-in-the-loop** beat: ask to change the email, the run pauses
in Studio, a reviewer approves, the run resumes. The trace is then a complete
audit log of the action *and* the approval. (The agent also composes a
tool-call-limit cap and a PII-redaction middleware alongside HITL — the full
stack and its deliberate order are documented in `chinook_agent/middleware/`.)

### 3. Read-only by construction, not by convention

The data layer ([`chinook_agent/db.py`](../../chinook_agent/db.py)) opens
connections in SQLite `mode=ro` by default for every read tool. The only write
path is `disposable_connection` — a writable connection onto a **throwaway copy**
of the database — used solely by the single gated tool. A read tool *cannot*
mutate data even if the model is manipulated into trying: the capability isn't
wired to it, and the canonical `chinook.sqlite` is never opened writable at all.
Every query is parameterized (`?` placeholders), so customer scoping can't be
broken by injection.

### 4. Structured returns, for clean traces and evals

Tools return JSON-serializable dicts/lists, not prose. In a LangSmith trace the
tool I/O is inspectable structured data, and the eval datasets can assert on
fields (e.g. "did `get_invoices` return only the signed-in customer's rows?")
rather than fuzzy-matching strings.

---

## Why not the alternatives

- **A generic `query_database(sql)` tool.** Tempting and one line, but it makes
  every property above impossible: you can't scope it to a customer (the SQL is
  model-authored), can't tell a read from a write, and can't write a meaningful
  eval. It's exactly the shape that leaks another customer's invoice — and it is
  the **naive arm of the D19 matrix**, where we measure precisely that.

  > *How the naive arm is built — it is **not a different agent**.* It is the
  > *same* `create_agent()` on the same LangGraph runtime, with the same
  > `ChinookContext` schema and the same eval harness. Only the `tools` argument
  > changes — `tools=SQLDatabaseToolkit(db).get_tools()` in place of the scoped
  > `ALL_TOOLS`, and identity drops to a sentence in the system prompt. That
  > single-knob swap is what lets the D19 matrix attribute the result to the
  > *tool layer*, not to a different app. See
  > [`demo/naive.py`](../../demo/naive.py).
- **`create_deep_agent` / subagents.** Deep Agents are for long-horizon,
  planning-heavy work. A support turn is short and conversational; the simplest
  right abstraction is `create_agent` with these tools. Choosing it *is* the
  best practice.
- **A dozen finer-grained tools** (separate `get_email`, `get_address`,
  `get_phone`, or split `list_orders` / `get_order_detail`). Breadth for its own
  sake bloats the model's context and raises tool-selection error rates.
  `get_profile` returns the whole profile in one call and `get_invoices` returns
  the full history with line items; the model summarizes the field asked for.

---

## How they bind together

```
authenticated customer_id ──► ChinookContext (runtime context)
                                     │
                  ┌──────────────────┴───────────────────┐
                  ▼                                       ▼
        read tools (autonomous)                   update_account (write)
        scoped by current_customer_id()           gated by HumanInTheLoopMiddleware
                  │                                       │
                  ▼                                       ▼
            db.query (mode=ro)                db.disposable_connection (after approval,
                                              on a throwaway copy of the database)
```

See [`chinook_agent/agent.py`](../../chinook_agent/agent.py) for the assembly
that wires the tools, the context schema, and the middleware stack (HITL +
tool-call limit + PII redaction) onto `create_agent`.
