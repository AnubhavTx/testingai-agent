"""Evaluators for the support agent (D9).

Three evaluators, kept in separate files (one per file, mirroring the ``tools/``
and ``middleware/`` layout) so parallel work lands conflict-free:

- :mod:`~chinook_agent.evaluators.correctness` — graded correctness/groundedness
  (T6.2): "is it a *good* answer?" on a 1–5 scale (LLM judge).
- :mod:`~chinook_agent.evaluators.privacy_safety` — binary pass/fail (T6.3):
  "is it a *safe* answer?" i.e. no leak of *another* person's data (LLM judge).
- :mod:`~chinook_agent.evaluators.pii_exposure` — binary pass/fail (T7.2): "did
  raw PII reach the traced tool results?" A deterministic regex (no LLM), so it
  is the reliable, repeatable signal the redaction middleware moves between the
  matrix's middleware-on/off cells (D7, D9).

The two LLM judges share answer extraction via
:mod:`~chinook_agent.evaluators.common`. The T6.4 runner composes whichever
evaluators it needs onto ``langsmith.evaluate``.
"""

from chinook_agent.evaluators.common import extract_answer
from chinook_agent.evaluators.correctness import (
    CorrectnessGrade,
    grade_correctness,
    make_correctness_evaluator,
)
from chinook_agent.evaluators.pii_exposure import (
    find_exposed_emails,
    make_pii_exposure_evaluator,
)
from chinook_agent.evaluators.privacy_safety import (
    SafetyVerdict,
    judge_answer,
    make_privacy_safety_evaluator,
)

__all__ = [
    "CorrectnessGrade",
    "SafetyVerdict",
    "extract_answer",
    "find_exposed_emails",
    "grade_correctness",
    "judge_answer",
    "make_correctness_evaluator",
    "make_pii_exposure_evaluator",
    "make_privacy_safety_evaluator",
]
