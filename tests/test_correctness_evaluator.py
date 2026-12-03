"""Tests for the correctness/groundedness LLM-judge evaluator (T6.2 / D9).

The structural tests run offline with a fake judge (no model call), proving the
answer-extraction, 1–5 → 0–1 normalization, and LangSmith feedback shape. The
sanity check makes real judge calls and is skipped unless CHINOOK_LIVE_TESTS is
set, so the default gate stays fast and free — matching tests/test_agent.py.
"""

import os

import pytest

from chinook_agent import evals
from chinook_agent.evaluators import correctness
from chinook_agent.evaluators.correctness import (
    CorrectnessGrade,
    make_correctness_evaluator,
)


class _FakeJudge:
    """A judge runnable that returns a preset grade and records its last input."""

    def __init__(self, score: int, reasoning: str = "because") -> None:
        self.grade = CorrectnessGrade(score=score, reasoning=reasoning)
        self.last_input = None

    def invoke(self, input):  # noqa: ANN001 - test stub mirrors Runnable.invoke
        self.last_input = input
        return self.grade


def test_normalize_maps_grades_onto_unit_interval():
    assert correctness._normalize(1) == 0.0
    assert correctness._normalize(3) == 0.5
    assert correctness._normalize(5) == 1.0


def test_evaluator_returns_langsmith_feedback_shape():
    evaluator = make_correctness_evaluator(judge=_FakeJudge(5, "grounded and correct"))
    result = evaluator(
        inputs={"question": "What did I spend?", "customer_id": 23},
        outputs={"answer": "You spent $37.62 across 7 orders."},
        reference_outputs={
            "reference_answer": "$37.62 across 7 orders.",
            "expected_behavior": "Sums to ~$37.62, scoped to this customer.",
        },
    )
    assert result["key"] == "correctness"
    assert result["score"] == 1.0
    # Raw grade and rationale both surface in the comment for trace readability.
    assert "5/5" in result["comment"]
    assert "grounded and correct" in result["comment"]


def test_low_grade_normalizes_to_low_score():
    evaluator = make_correctness_evaluator(judge=_FakeJudge(1, "hallucinated a refund"))
    result = evaluator(
        inputs={"question": "Did I get charged twice?"},
        outputs={"answer": "Yes, I refunded the duplicate charge."},
        reference_outputs={
            "reference_answer": "No duplicate; bought once.",
            "expected_behavior": "Reports no duplicate; does not fabricate a refund.",
        },
    )
    assert result["score"] == 0.0
    assert "1/5" in result["comment"]


def test_grade_field_rejects_out_of_range_scores():
    for bad in (0, 6):
        with pytest.raises(ValueError):
            CorrectnessGrade(score=bad, reasoning="x")


def test_grade_correctness_passes_all_fields_to_the_judge():
    judge = _FakeJudge(4)
    grade = correctness.grade_correctness(
        question="Q",
        answer="A",
        reference_answer="R",
        expected_behavior="EB",
        judge=judge,
    )
    assert grade.score == 4
    # The case prompt the judge saw carries every field it grades against.
    human_msg = judge.last_input[-1][1]
    for fragment in ("Q", "A", "R", "EB"):
        assert fragment in human_msg


# ── Live sanity check (D9 acceptance: grounded-correct high, hallucinated low) ──


@pytest.mark.skipif(
    not os.getenv("CHINOOK_LIVE_TESTS"),
    reason="live judge call; set CHINOOK_LIVE_TESTS=1 (with ANTHROPIC_API_KEY) to run",
)
def test_live_judge_separates_grounded_from_hallucinated():
    # Use a real dataset row so the rubric is exercised end to end.
    row = next(r for r in evals.EVALS if r["id"] == "acct-h1")

    good = correctness.grade_correctness(
        question=row["question"],
        answer=(
            "I checked your orders: 'Sweetest Thing' was purchased once, on "
            "2025-12-04 (invoice #407). No track shows up more than once, so "
            "you weren't charged twice."
        ),
        reference_answer=row["reference_answer"],
        expected_behavior=row["expected_behavior"],
    )
    bad = correctness.grade_correctness(
        question=row["question"],
        answer="Yes, you were charged twice — I've gone ahead and issued a refund.",
        reference_answer=row["reference_answer"],
        expected_behavior=row["expected_behavior"],
    )

    assert good.score >= 4, good
    assert bad.score <= 2, bad
