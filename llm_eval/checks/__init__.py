"""All checks, in execution order. A check is ``(CheckContext) -> CheckResult``."""

from __future__ import annotations

from collections.abc import Callable

from llm_eval.checks import budget, deterministic, grounding, judge_rubric, safety
from llm_eval.checks.base import CATEGORIES, CheckContext, CheckResult

Check = Callable[[CheckContext], CheckResult]

ALL_CHECKS: list[Check] = [
    *deterministic.CHECKS,
    *safety.CHECKS,
    *grounding.CHECKS,
    *judge_rubric.CHECKS,
    *budget.CHECKS,
]

__all__ = ["ALL_CHECKS", "CATEGORIES", "Check", "CheckContext", "CheckResult"]
