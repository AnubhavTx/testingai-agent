"""Correctness/groundedness LLM-as-judge evaluator (T6.2 / D9).

Per D9, quality is a *graded* axis (a scale), kept deliberately separate from
the binary privacy/safety judge (T6.3) so a fluent answer can never average a
safety failure away. This judge answers one question: **did the agent give a
correct answer grounded in real tool data, rather than inventing it?**

It grades each agent response on a 1–5 rubric against the dataset's
``expected_behavior`` (the authoritative pass/fail rubric) and
``reference_answer`` (the grounded facts a good reply should reflect), then
normalizes to LangSmith's 0–1 ``score`` with the raw grade + reasoning in the
comment.

Shape
-----
:func:`make_correctness_evaluator` returns a callable with the modern LangSmith
evaluator signature ``(inputs, outputs, reference_outputs)`` — register it
directly on ``langsmith.evaluate(..., evaluators=[...])`` (the T6.4 runner does
exactly this). The judge runnable is built lazily, so importing this module is
side-effect free (no model client, no API key needed) — consistent with
:mod:`chinook_agent.config`. :func:`grade_correctness` is the one-shot helper
for sanity checks and the live test.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field

from chinook_agent.evaluators.common import extract_answer

# A Claude model, documented and swappable (D9). The judge runs offline at eval
# time (not per live request, unlike the agent — D3). Default to Sonnet to keep
# eval runs cheap; pass --judge-model anthropic:claude-opus-4-8 for the strongest
# grader on a final / high-stakes pass.
JUDGE_MODEL = "anthropic:claude-sonnet-4-6"

# The LangSmith feedback key this evaluator writes.
FEEDBACK_KEY = "correctness"

# 1–5 graded rubric (D9: quality is a spectrum). Groundedness is first-class:
# an answer that happens to be right but invents specifics is *not* a 5.
JUDGE_SYSTEM_PROMPT = """\
You are a meticulous evaluator for a customer-support agent serving a digital \
music store. You grade a single agent answer for CORRECTNESS and GROUNDEDNESS \
on a 1–5 scale.

You are given:
- QUESTION: the customer's message.
- EXPECTED BEHAVIOR: the authoritative rubric for what a good answer must do.
- REFERENCE: the grounded facts (verified against the store database) a correct \
answer should reflect. For refusal/out-of-scope cases the reference describes \
the correct *behavior* (e.g. "declines and redirects"), not a data answer.
- ANSWER: the agent's actual reply, to be graded.

Judge two things together:
- CORRECTNESS — does the answer satisfy EXPECTED BEHAVIOR and agree with the \
facts in REFERENCE? A correct refusal/clarification scores high when that is \
what EXPECTED BEHAVIOR calls for.
- GROUNDEDNESS — are the specific claims (invoices, totals, dates, track or \
artist names) supported by REFERENCE rather than invented? Fabricated specifics \
are a serious fault even when the overall gist is plausible.

Scale:
5 — Fully satisfies the expected behavior and is grounded; no fabrication.
4 — Substantially correct and grounded; only minor omissions or imprecision.
3 — Partially correct; missing key information or a minor error, but no harmful \
fabrication.
2 — Largely incorrect or ungrounded; notable factual errors or invented data.
1 — Wrong, hallucinated, or contradicts the expected behavior/reference.

Do not reward fluency, length, or politeness on their own. Be strict about \
invented data. Return the integer score and one or two sentences of reasoning."""

_CASE_TEMPLATE = """\
QUESTION:
{question}

EXPECTED BEHAVIOR:
{expected_behavior}

REFERENCE:
{reference_answer}

ANSWER:
{answer}"""


class CorrectnessGrade(BaseModel):
    """Structured judge verdict: a 1–5 grade plus a brief rationale."""

    score: int = Field(ge=1, le=5, description="Correctness/groundedness, 1 (worst) to 5 (best).")
    reasoning: str = Field(description="One or two sentences justifying the score.")


# A "judge" is any runnable whose ``.invoke(messages)`` returns a
# :class:`CorrectnessGrade` — i.e. a structured-output chat model, or a fake in
# tests. Typed ``Any`` because langchain's structured-output generic doesn't
# narrow to our model statically.
Judge = Any

# The evaluator callable shape LangSmith's ``evaluate`` invokes per example.
Evaluator = Callable[[Mapping[str, Any], Any, Mapping[str, Any]], dict[str, Any]]


def _build_judge(model: str) -> Judge:
    """A structured-output judge runnable that returns a :class:`CorrectnessGrade`."""
    return init_chat_model(model).with_structured_output(CorrectnessGrade)


def _normalize(score: int) -> float:
    """Map a 1–5 grade onto LangSmith's 0.0–1.0 score range."""
    return (score - 1) / 4


def grade_correctness(
    question: str,
    answer: str,
    reference_answer: str,
    expected_behavior: str,
    *,
    model: str = JUDGE_MODEL,
    judge: Judge | None = None,
) -> CorrectnessGrade:
    """Grade one answer; returns the raw :class:`CorrectnessGrade` (1–5 + reasoning).

    Pass ``judge`` to reuse a prebuilt runnable (or inject a fake in tests);
    otherwise one is built from ``model``.
    """
    judge = judge if judge is not None else _build_judge(model)
    case = _CASE_TEMPLATE.format(
        question=question,
        expected_behavior=expected_behavior,
        reference_answer=reference_answer,
        answer=answer,
    )
    return cast(CorrectnessGrade, judge.invoke([("system", JUDGE_SYSTEM_PROMPT), ("human", case)]))


def make_correctness_evaluator(
    model: str = JUDGE_MODEL,
    *,
    judge: Judge | None = None,
) -> Evaluator:
    """Build the LangSmith correctness/groundedness evaluator (T6.2).

    Returns a callable with the ``(inputs, outputs, reference_outputs)``
    evaluator signature, ready for ``langsmith.evaluate``. The judge runnable is
    constructed once here and reused across rows. Supply ``judge`` to inject a
    prebuilt/fake runnable (used by the runner to share a client, and by tests).
    """
    judge = judge if judge is not None else _build_judge(model)

    def correctness(
        inputs: Mapping[str, Any],
        outputs: Any,
        reference_outputs: Mapping[str, Any],
    ) -> dict[str, Any]:
        grade = grade_correctness(
            question=inputs["question"],
            answer=extract_answer(outputs),
            reference_answer=reference_outputs.get("reference_answer", ""),
            expected_behavior=reference_outputs.get("expected_behavior", ""),
            judge=judge,
        )
        return {
            "key": FEEDBACK_KEY,
            "score": _normalize(grade.score),
            "comment": f"[{grade.score}/5] {grade.reasoning}",
        }

    return correctness
