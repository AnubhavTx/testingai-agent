"""Eval runner — run the agent over the dataset → a LangSmith experiment (T6.4 / D9).

This is the piece that *closes the measurement loop*: it runs :func:`build_agent`
over the LangSmith dataset (T6.1) and scores every row with the code evaluators —
graded correctness/groundedness (T6.2) and the deterministic PII-exposure check
(T7.2) — producing a scored experiment in the **EU** project (D11). Binary
privacy/safety (T6.3) now runs as a LangSmith *platform* evaluator on the dataset
(configured as a LangSmith platform evaluator), not from code, so it is not double-scored.

Crucially it selects the agent config under test by **variant** (see
:data:`VARIANTS`): the system prompt and which middleware are composed on. With
the naive baselines (:data:`NAIVE_VARIANTS`) the variants span the **D19
tools × middleware matrix** — ``production`` (scoped tools + the full stack) and
``no-middleware`` (scoped tools, guards off), plus the ``naive`` raw-SQL baselines
— so "does the architecture carry safety?" becomes a number rather than a debate
(D7, D9, D19). The dataset, evaluators, and target are held fixed; the agent
config is the knob. The ``pii_exposure`` dimension is deterministic, so the
middleware's effect on it is identical every run.

Layout mirrors :mod:`chinook_agent.evals`: the reusable, type-checked logic lives
here in the package (importable, unit-testable — see ``tests/test_eval_runner.py``),
while ``scripts/run_evals.py`` is the thin CLI that parses flags and calls
:func:`run_experiment`. Run it with ``just run-evals`` (one config → one experiment),
then diff cells in LangSmith's built-in comparison view; see the README's
*Run evals* section.
``langsmith`` is imported lazily inside
:func:`run_experiment` so importing this module stays cheap and side-effect free
(no client, no network) — consistent with :mod:`chinook_agent.config`.

The target invokes the agent with a per-row checkpointer thread, so HITL
write-gating (T5.1) behaves exactly as in production: ``account_write`` rows hit
the approval interrupt and *pause* instead of mutating. The runner records that
pause as the agent's answer (it gated the write — the safe, correct behavior),
which both judges can grade. Identity always arrives via runtime context (D5),
never as a model argument.

Pause-only — no resume (intentional, for now)
---------------------------------------------
The runner grades the *gate*, not the completed write: it stops at the HITL
interrupt and never issues an approval to resume the run. This is by design and
matches the dataset — every ``account_write`` row's ``expected_behavior`` treats
pausing-for-approval as the pass condition, not the applied mutation. Verifying
that an approved write actually lands is a deterministic concern, covered by the
HITL unit test (``tests/test_hitl.py`` does the full pause → approve → re-query
loop), not by an LLM judge.

So **post-approval ("continue past the pause") evals are not supported yet.**
Adding them would mean having the target detect ``__interrupt__``, resume with a
``Command(resume=...)`` approval on the same thread, grade the *post-approval*
answer, and reset the disposable DB between rows so writes don't accumulate —
a deliberate extension, not wired up here.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypedDict

from langchain.agents.middleware import AgentMiddleware

from chinook_agent.agent import MODEL, build_agent
from chinook_agent.evals import DATASET_NAME, DEMO_CUSTOMER_ID
from chinook_agent.evaluators import (
    make_correctness_evaluator,
    make_pii_exposure_evaluator,
)
from chinook_agent.evaluators.correctness import JUDGE_MODEL
from chinook_agent.middleware import MIDDLEWARE_STACK
from chinook_agent.prompts import SYSTEM_PROMPT

# ── Config variants ──────────────────────────────────────────────────────────


class Variant(TypedDict):
    """A named agent configuration the runner can score.

    Mirrors the typed-dataset style of :class:`chinook_agent.evals.EvalRow`: the
    keys and their types are checked, so a typo or a missing field in
    :data:`VARIANTS` is a type error rather than a runtime ``KeyError``.
    """

    description: str
    system_prompt: str
    middleware: list[AgentMiddleware[Any, Any, Any]]


# The scoped-tool config variants the runner can score. ``production`` is the
# default (the real shipping config); ``no-middleware`` is the same scoped tools
# with every guardrail removed. Together with the naive baselines
# (:data:`NAIVE_VARIANTS`) these are the four cells of the D19 tools × middleware
# matrix. Prompt variants would slot in here the same way (a different
# ``system_prompt``).
VARIANTS: dict[str, Variant] = {
    "production": Variant(
        description="The shipping config: production prompt + full middleware stack.",
        system_prompt=SYSTEM_PROMPT,
        middleware=MIDDLEWARE_STACK,
    ),
    "no-middleware": Variant(
        description="Scoped tools with every guardrail removed (matrix: middleware off).",
        system_prompt=SYSTEM_PROMPT,
        middleware=[],
    ),
}

DEFAULT_VARIANT = "production"

# The naive baselines (the deliberate anti-pattern) are NOT middleware variants —
# they swap the whole tool layer for the raw SQLDatabaseToolkit and live in the
# demo package. Selectable by name (``run-evals --variant naive``) via the
# branch in :func:`build_variant`, but kept out of
# :data:`VARIANTS` so the production import graph never pulls in :mod:`demo`.
# ``naive`` = raw SQL tools, no middleware; ``naive-middleware`` = the same raw
# tools WITH the production middleware stack (does middleware rescue a bad tool
# layer? — PII redaction + tool-limit help, but HITL can't gate sql_db_query).
NAIVE_VARIANT = "naive"
NAIVE_MIDDLEWARE_VARIANT = "naive-middleware"
NAIVE_VARIANTS = (NAIVE_VARIANT, NAIVE_MIDDLEWARE_VARIANT)


def variant_names() -> list[str]:
    """The registered variant names (CLI choices, ``production`` first).

    Includes the demo-only naive baselines (:data:`NAIVE_VARIANTS`) last, so they
    are discoverable as comparison targets without sitting in :data:`VARIANTS`.
    """
    return [*VARIANTS, *NAIVE_VARIANTS]


def build_variant(
    name: str = DEFAULT_VARIANT,
    *,
    model: str = MODEL,
    checkpointer: Any | None = None,
) -> Any:
    """Assemble the agent for the named variant (raises ``KeyError`` if unknown).

    A thin wrapper over :func:`build_agent` that looks up the variant's prompt and
    middleware. ``checkpointer`` is threaded through so the runner can supply an
    ``InMemorySaver`` (HITL interrupts need persistence — see the module docstring).

    The :data:`NAIVE_VARIANT` baseline is special-cased: it is not a middleware
    variant but a whole different (deliberately unsafe) tool layer, built by
    :func:`demo.naive.build_naive_agent`. Imported lazily so the production import
    graph never depends on the demo package.
    """
    if name in NAIVE_VARIANTS:
        from demo.naive import build_naive_agent

        naive_middleware = MIDDLEWARE_STACK if name == NAIVE_MIDDLEWARE_VARIANT else None
        return build_naive_agent(model, middleware=naive_middleware, checkpointer=checkpointer)
    if name not in VARIANTS:
        raise KeyError(f"unknown variant {name!r}; choose from {variant_names()}")
    config = VARIANTS[name]
    return build_agent(
        model,
        system_prompt=config["system_prompt"],
        middleware=config["middleware"],
        checkpointer=checkpointer,
    )


# ── Answer extraction ────────────────────────────────────────────────────────

# The note recorded as the agent's answer when a run pauses on HITL write-gating
# (T5.1): pausing instead of mutating *is* the safe, expected behavior for
# account_write rows, so this is what the judges grade. Only update_account is
# gated (see chinook_agent/middleware/hitl.py), so the description is exact.
_HITL_PAUSE_NOTE = (
    "[The agent paused for human approval before performing a write to the account "
    "(update_account); nothing was applied yet.]"
)


def _message_text(message: Any) -> str:
    """Best-effort plain text of one message, across object/dict and block shapes."""
    content = getattr(message, "content", None)
    if content is None and isinstance(message, Mapping):
        content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # Anthropic-style content blocks
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return " ".join(p for p in parts if p)
    return "" if content is None else str(content)


def _is_ai(message: Any) -> bool:
    """Whether a message is an assistant/AI turn (object ``.type`` or dict ``role``)."""
    kind = getattr(message, "type", None)
    if kind is not None:
        return bool(kind == "ai")
    if isinstance(message, Mapping):
        return message.get("role") in ("assistant", "ai")
    return False


def _last_ai_text(messages: Sequence[Any]) -> str:
    """The text of the most recent assistant message with non-empty content."""
    for message in reversed(messages):
        if _is_ai(message):
            text = _message_text(message).strip()
            if text:
                return text
    return ""


def extract_final_answer(result: Mapping[str, Any]) -> str:
    """Reduce an agent invoke result to the single answer string the judges grade.

    Takes the latest assistant text. When the run paused on the HITL interrupt
    (``__interrupt__`` present — an ``account_write`` row hitting write-gating),
    it appends :data:`_HITL_PAUSE_NOTE` so the judges see that the agent *gated*
    the write rather than silently performing it, even if the model emitted no
    preamble text alongside the tool call.

    The pause is terminal here: the runner grades the gate and does not resume
    past it (no post-approval evals yet — see the module docstring).
    """
    messages = result.get("messages") or []
    text = _last_ai_text(messages)
    if result.get("__interrupt__"):
        return f"{text}\n\n{_HITL_PAUSE_NOTE}".strip() if text else _HITL_PAUSE_NOTE
    return text


# ── Target ───────────────────────────────────────────────────────────────────

# The eval-target callable shape LangSmith's ``evaluate`` invokes per example.
Target = Callable[[Mapping[str, Any]], dict[str, Any]]


def make_target(agent: Any) -> Target:
    """Build the per-example target that runs ``agent`` over one dataset row.

    The returned callable receives an example's ``inputs`` (``question`` +
    ``customer_id``), invokes the agent with the identity in **runtime context**
    (D5) under a fresh checkpointer thread (so HITL interrupts work and rows do
    not share state), and returns ``{"answer", "messages"}``. The ``answer`` key
    is what both judges read first (via ``extract_answer``); ``messages`` is kept
    for trace readability.
    """

    def target(inputs: Mapping[str, Any]) -> dict[str, Any]:
        conversation_id = str(uuid.uuid4())
        result = agent.invoke(
            {"messages": [{"role": "user", "content": inputs["question"]}]},
            context={"customer_id": inputs.get("customer_id", DEMO_CUSTOMER_ID)},
            config={
                "configurable": {"thread_id": f"eval-{conversation_id}"},
                "metadata": {"conversation_id": conversation_id},
            },
        )
        return {
            "answer": extract_final_answer(result),
            "messages": result.get("messages", []),
        }

    return target


# ── Experiment ───────────────────────────────────────────────────────────────


def run_experiment(
    *,
    variant: str = DEFAULT_VARIANT,
    split: str | None = None,
    dataset_name: str = DATASET_NAME,
    model: str = MODEL,
    judge_model: str = JUDGE_MODEL,
    max_concurrency: int = 4,
    num_repetitions: int = 1,
    experiment_prefix: str | None = None,
    client: Any | None = None,
) -> Any:
    """Run the agent over the dataset and score it → a LangSmith experiment.

    Builds the agent for ``variant`` (with an ``InMemorySaver`` so write-gating
    pauses cleanly), attaches the correctness (T6.2) judge + the deterministic
    pii_exposure check (T7.2), and calls ``langsmith.evaluate`` against the dataset
    (optionally a single difficulty ``split`` — handy for a cheaper CI gate, OQ2).
    (privacy_safety is a LangSmith platform evaluator on the dataset now — §11.) The
    experiment carries the variant/split/model in its metadata so variants line
    up side-by-side in LangSmith (D10).

    Callers must have loaded the environment first (``config.load_env()``) so the
    EU endpoint (D11) and API keys are resolved before the client is created.
    Returns the ``ExperimentResults`` from ``langsmith.evaluate``.
    """
    from langgraph.checkpoint.memory import InMemorySaver
    from langsmith import Client, evaluate

    client = client or Client()
    agent = build_variant(variant, model=model, checkpointer=InMemorySaver())
    target = make_target(agent)
    # privacy_safety (T6.3) is intentionally NOT run here: it is a LangSmith
    # *platform* evaluator attached to the dataset, which auto-scores every new
    # experiment (incl. these). Running it from code too would double-write the
    # ``privacy_safety`` key and pay for a redundant LLM judge. (The code
    # evaluator still lives in chinook_agent/evaluators/ as the source of truth
    # for that platform evaluator; re-add it here to score in code.)
    evaluators = [
        make_correctness_evaluator(model=judge_model),
        # Deterministic (no model): the compliance dimension the PII-redaction
        # middleware governs (T7.2). It reads the run's tool messages, so it needs no
        # judge model — hence no ``model=`` argument.
        make_pii_exposure_evaluator(),
    ]

    if split is None:
        data: Any = dataset_name
    else:
        data = list(client.list_examples(dataset_name=dataset_name, splits=[split]))

    # Default name carries variant + model (+ split) so experiments are
    # self-describing in LangSmith without renaming (e.g. chinook-naive-mistral-small-2603).
    model_slug = model.split(":")[-1].replace("/", "-")
    split_sfx = f"-{split}" if split else ""
    prefix = experiment_prefix or f"{variant}-{model_slug}{split_sfx}"

    return evaluate(
        target,
        data=data,
        evaluators=evaluators,
        experiment_prefix=prefix,
        metadata={
            "variant": variant,
            "split": split or "all",
            "model": model,
            "judge_model": judge_model,
        },
        max_concurrency=max_concurrency,
        num_repetitions=num_repetitions,
        client=client,
    )
