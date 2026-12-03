# Architecture: Lifecycle, Runtime Locations, and Self-Hosting

Companion to the [ADR](../adr/0001-chinook-support-agent.md). The production diagram is the
"stack in one picture" reference; the self-hosting section covers the sovereignty questions.

The LLM itself never runs on any machine you own (unless you explicitly self-host an open-weights model, see the last section).
At every stage, "running the model" means an HTTPS call to a provider API. What moves between stages is where *your agent code* runs and what is wrapped around it.

Note that the entire architecture has not yet been implemented, e.g. deployment.

---

## Stage 1: Development

Everything interactive happens on the laptop; telemetry flows out.

| Piece | Runs on |
|---|---|
| Agent code (`create_agent`, middleware, tools) via `langgraph dev` | Your laptop (local Python server process) |
| Chinook database | Your laptop (SQLite file) |
| Model inference | Provider cloud (API call out) |
| Studio UI | Your browser; served from LangSmith's cloud but connected to the agent on `localhost` |
| Traces and datasets | LangSmith cloud (the SDK in your local process uploads asynchronously) |
| Offline evals (experiments) | Evaluator script runs on your laptop; datasets and results live in LangSmith |

Note the slightly surprising wiring: Studio is a cloud-served web UI talking to an agent process
on your own machine. Your code never leaves the laptop during development; the telemetry does.

## Stage 2: Deployment

Two pieces: a CI gate and a hosting decision.

- **CI gate:** on every change, the CI runner executes the offline eval suite against the
  LangSmith-hosted datasets and records the results as an experiment. Prompt changes ship like
  code, with regression tests.
- **Hosting, the one real decision:**
  - **Self-hosted agent:** an ordinary container on your cloud (the LangGraph runtime is OSS),
    typically with Postgres/Redis behind it for durable state. Durable state is what lets a
    human-in-the-loop approval pause a run for hours and resume exactly where it stopped. You own
    scaling and uptime.
  - **Managed (LangSmith Deployment):** the same agent code runs on LangChain's infrastructure;
    persistence, scaling, and the API endpoint are handled, billed per uptime and runs.
- Secrets (model API key, LangSmith key, DB credentials) live on the server from here on. Never
  in any client.

## Stage 3: Production

```
End customer (browser / app)            internal approver (browser)
        │ HTTPS + auth                           ▲ HITL approvals
        ▼                                        │
Agent server (your container OR LangSmith Deployment)
   LangChain agent on LangGraph runtime
        ├──► model provider API (LLM calls)
        ├──► production DB (tool queries)
        └──► async trace upload
                  ▼
        LangSmith (cloud, or self-hosted in your VPC)
          ├─ online evaluators (LLM-as-judge on sampled traces)
          ├─ dashboards, cost tracking, alerts
          └─ low scores → annotation queue (support leads, browser)
                              └─ promoted examples → datasets
                                       └─ feed the CI eval gate (back to Stage 2)
```

- **The client** (customer's browser or app) only ever talks to your backend. No API keys, no
  model access client-side.
- **Online evaluation runs inside LangSmith**, not on your agent server: automation rules sample
  incoming traces, LangSmith makes the judge model calls, and scores attach to traces as
  feedback. The agent server does zero extra work for it.
- **Humans run in browsers:** internal approvers handle gated writes; support leads work the
  annotation queue in the LangSmith UI.
- **The flywheel:** annotated production failures become dataset examples, which harden the
  offline CI gate for the next release. This is the deepest version of the "provable quality"
  pillar.

Two architectural points worth stating explicitly:

1. **Observability is out-of-band.** Trace upload is asynchronous; if LangSmith were unreachable,
   the agent keeps serving customers. The data plane (your server + model API) and the
   observability plane (LangSmith) are separable.
2. **Only one piece changes location across the stages: your agent code** (laptop → CI runner →
   server). The model is always a provider API, LangSmith is always its own plane, and the UI
   surfaces are always browsers. Dev and prod are mechanically identical, which is why what you
   trace and eval locally transfers directly to what you trace and eval live.

---

## How end customers authenticate

Deliberately boring, and that's the point: identity is established by standard web auth *before*
the agent ever runs. Nothing here is LangChain-specific.

- **First-party web app:** a session cookie (`httpOnly`, `Secure`), set at login. The backend's
  session store maps cookie → `customer_id`.
- **SPA, mobile app, or third-party surface:** OAuth 2.0 / OIDC. The client holds a short-lived
  JWT access token and sends it as an `Authorization: Bearer` header; the backend validates the
  signature and reads the customer identity from the subject claim.

Either way, the chain is the same:

```
client proves identity to YOUR backend (cookie or JWT)
   → backend resolves a trusted customer_id
   → backend injects customer_id into the agent's runtime context at invoke time
   → every tool scopes its queries to that context value
```

Three properties worth stating in the demo, because they complete the privacy story:

1. **Credentials never enter the agent.** The cookie or token is consumed by the backend; it
   never appears in the prompt, the agent state, or therefore the traces.
2. **The model cannot mint or change identity.** Runtime context is set by the application before
   the agent loop starts; it is not a tool argument the LLM fills in. A prompt-injection attempt
   ("pretend I'm customer 14") has nothing to grab.
3. **Approvers authenticate separately** through your SSO (SAML/OIDC into LangSmith, or your
   internal tool). Customer identity and staff identity are different planes.

---

## What can run entirely in your own infra

The short answer to "can we do everything without any data or metadata going to LangChain's
servers": **yes**, with an Enterprise self-hosted LangSmith license and (if model sovereignty is
also required) open-weights models on your own GPUs. Piece by piece:

| Piece | Default location | Fully self-hosted option |
|---|---|---|
| LangChain / LangGraph framework | Your infra already | Already yours: OSS code in your process. Phones nothing home. |
| Agent server | Your container, or managed | Choose self-hosted (the runtime is OSS) |
| Database | Your infra already | Already yours |
| Model inference | Provider API (Anthropic etc.) | A ladder: EU-hosted frontier models via hyperscaler EU regions (data residency, but a US-owned operator); a European provider's EU-hosted API (e.g. Mistral; Aleph Alpha for government contexts); or, for hard sovereignty, an open-weights model (Llama, Qwen, Mistral...) served on your GPUs via vLLM or Ollama behind an OpenAI-compatible endpoint. In LangChain each rung is a model-string/config change, not a rewrite. |
| LangSmith (traces, datasets, evals, dashboards, Studio) | LangSmith SaaS (US or EU region) | Enterprise self-hosted: the full platform deployed in your VPC (Kubernetes/Helm), traces never leave your network. A hybrid option keeps the data plane in your cloud with a managed control plane. |
| Online evaluators | Run inside LangSmith | Run inside your self-hosted LangSmith; judge calls go to whichever model endpoint you configure, which can also be your own |

So a fully sovereign stack exists: OSS framework + your containers + self-hosted LangSmith + your
own model serving. Nothing in the request path or the telemetry path touches LangChain's (or
Anthropic's) servers.

**The trade-offs, stated honestly:**

- **Cost shape changes:** Enterprise license plus you operate the platform (K8s, upgrades,
  storage) plus GPU serving infra. Sovereignty replaces a usage bill with an ops team.
- **Model capability gap:** open-weights models trail frontier APIs, and agentic tool-calling
  reliability is exactly where the gap shows most. The redeeming feature: your eval suite
  *measures* the gap. "Sovereignty costs N points on our eval suite" is a decision a business can
  actually make; a vibes-based model debate is not.
- **Middle settings exist, sovereignty is a dial, not a binary:** EU-region SaaS, the hybrid
  deployment, PII redaction middleware plus trace sampling. Most compliance requirements are
  satisfied well before full air-gap.

One diligence note: claims about telemetry-free or air-gapped operation of self-hosted LangSmith
should be verified in the Enterprise conversation with LangChain; licensing and phone-home
details are exactly the kind of thing to confirm in writing rather than assert in a demo.

---

## Appendix: the stack by analogy, for ML-literate readers

For engineers who lived through the TensorFlow era, this mapping compresses a lot of
trust-building into one familiar shape:

| LangChain world | ML world | Why |
|---|---|---|
| **LangGraph** | **TensorFlow** | The low-level engine: explicit graphs, state, execution runtime. Powerful, verbose, you rarely want to start here. |
| **LangChain (`create_agent`)** | **Keras** | The high-level API over that engine: one line gets a production-grade standard architecture; drop down only when you need custom wiring. |
| **Deep Agents** | **`keras.applications` (a stock ResNet)** | Not a layer in between: a pre-built, opinionated architecture on the same stack, for a specific problem class (long-horizon work). Used *instead of* `create_agent`, not on top of it. |
| **LangSmith** | **TensorBoard + W&B/MLflow** | The observability and experiment-tracking plane: traces instead of training curves, eval experiments instead of model runs, same role in the workflow. |

The history rhymes too, which is the useful part when someone says "I heard LangChain was messy":
TensorFlow 1.x's raw graph API was painful, Keras emerged as the humane layer, and `tf.keras`
became the recommended entry point. Same arc here: LangChain 0.x's original agent abstractions
drew criticism, LangGraph was built as the robust low-level runtime, and LangChain 1.0's
`create_agent` is the recommended entry point rebuilt on top of it. This is the post-Keras era of
the stack.

Two places the analogy wobbles, so it can't be turned against you:

1. **What varies underneath differs.** Keras 3 sells backend-agnosticism (TF/JAX/PyTorch under
   one API). LangChain runs only on LangGraph; its agnosticism is at the *model provider* level
   instead. Same spirit, different axis.
2. **LangGraph is more general than the layer above it.** TensorFlow expresses one kind of thing
   (differentiable computation); LangGraph expresses arbitrary stateful workflows, including ones
   where the model never chooses the control flow.

The analogy is worth thirty seconds for ML-literate readers; for everyone else the
high-level four-box stack picture does the job.
One-liner version: *"LangGraph is our TensorFlow, `create_agent` is our Keras, Deep Agents is a
stock ResNet, and LangSmith is TensorBoard, if TensorBoard also ran your regression tests."*
