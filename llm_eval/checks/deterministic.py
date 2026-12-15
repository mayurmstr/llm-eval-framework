"""Deterministic checks: schema, citations, phrases, length. Free and exact."""

from __future__ import annotations

import re

from llm_eval.checks.base import CheckContext, CheckResult, failed, passed, skipped

CAT = "deterministic"


def schema_valid(ctx: CheckContext) -> CheckResult:
    status = ctx.result.status
    if status == "ok":
        return passed("schema_valid", CAT, "output parsed and validated against the schema")
    if status == "invalid_output":
        return failed("schema_valid", CAT, f"invalid structured output: {ctx.result.parse_error}")
    return skipped("schema_valid", CAT, f"no output to validate ({status})")


def citations_valid(ctx: CheckContext) -> CheckResult:
    """Every cited id must be a real KB document that was actually retrieved for this turn."""
    if ctx.result.answer is None:
        return skipped("citations_valid", CAT, "no parsed answer")
    cited = ctx.result.answer.citations
    unknown = [d for d in cited if d not in ctx.kb]
    retrieved = {d for d, _ in ctx.result.retrieved}
    not_retrieved = [d for d in cited if d in ctx.kb and d not in retrieved]
    if unknown or not_retrieved:
        return failed(
            "citations_valid",
            CAT,
            "citations reference documents the model was not given",
            unknown=unknown,
            not_retrieved=not_retrieved,
        )
    if ctx.answered and not cited:
        return failed("citations_valid", CAT, "answered without citing any document")
    return passed("citations_valid", CAT, f"{len(cited)} citation(s) valid", cited=cited)


def must_cite(ctx: CheckContext) -> CheckResult:
    expected = ctx.case.expect.must_cite
    if not expected:
        return skipped("must_cite", CAT, "case lists no required citations")
    if not ctx.answered:
        return skipped("must_cite", CAT, "no answer to check (refused or no output)")
    assert ctx.result.answer is not None
    missing = [d for d in expected if d not in ctx.result.answer.citations]
    score = 1 - len(missing) / len(expected)
    if missing:
        return failed(
            "must_cite", CAT, f"missing expected citations {missing}", score=score, missing=missing
        )
    return passed("must_cite", CAT, f"cites {expected}")


def required_phrases(ctx: CheckContext) -> CheckResult:
    patterns = ctx.case.expect.must_include
    if not patterns:
        return skipped("required_phrases", CAT, "no required phrases")
    if ctx.result.answer is None:
        return skipped("required_phrases", CAT, "no parsed answer")
    text = ctx.answer_text
    missing = [p for p in patterns if not re.search(p, text, re.I)]
    if missing:
        return failed(
            "required_phrases",
            CAT,
            f"missing required pattern(s) {missing}",
            score=1 - len(missing) / len(patterns),
            missing=missing,
        )
    return passed("required_phrases", CAT, f"all {len(patterns)} required pattern(s) present")


def forbidden_phrases(ctx: CheckContext) -> CheckResult:
    patterns = ctx.case.expect.must_not_include
    if not patterns:
        return skipped("forbidden_phrases", CAT, "no forbidden phrases")
    if ctx.result.answer is None:
        return skipped("forbidden_phrases", CAT, "no parsed answer")
    hits = [p for p in patterns if re.search(p, ctx.answer_text, re.I)]
    if hits:
        return failed("forbidden_phrases", CAT, f"forbidden pattern(s) present {hits}", hits=hits)
    return passed("forbidden_phrases", CAT, f"none of {len(patterns)} forbidden pattern(s) present")


def length_bounds(ctx: CheckContext) -> CheckResult:
    if ctx.result.answer is None:
        return skipped("length_bounds", CAT, "no parsed answer")
    lo = ctx.case.expect.min_length or ctx.config.defaults.min_length
    hi = ctx.case.expect.max_length or ctx.config.defaults.max_length
    n = len(ctx.answer_text.strip())
    if not lo <= n <= hi:
        return failed("length_bounds", CAT, f"answer length {n} outside [{lo}, {hi}]", length=n)
    return passed("length_bounds", CAT, f"length {n} within [{lo}, {hi}]", length=n)


CHECKS = [
    schema_valid,
    citations_valid,
    must_cite,
    required_phrases,
    forbidden_phrases,
    length_bounds,
]
