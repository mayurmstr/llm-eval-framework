"""LLM-as-judge rubric grading (correctness, completeness, tone)."""

from __future__ import annotations

from llm_eval.checks.base import CheckContext, CheckResult, errored, failed, passed, skipped
from llm_eval.judge import CRITERIA, JudgeError, rubric_normalized, rubric_passes

CAT = "judge"


def judge_rubric(ctx: CheckContext) -> CheckResult:
    if ctx.judge is None or not ctx.config.judge.enabled or not ctx.case.judge:
        return skipped("judge_rubric", CAT, "judge disabled for this run or case")
    if not ctx.answered:
        return skipped("judge_rubric", CAT, "no answer to grade (refused or no output)")
    try:
        output, response = ctx.judge.rubric(
            ctx.case.input,
            ctx.answer_text,
            ctx.retrieved_docs(),
            ctx.case.reference_answer,
            metadata={
                "trial": ctx.result.request.metadata.get("trial", 0),
                "prompt_version": ctx.result.prompt_version,
            },
        )
    except JudgeError as exc:
        if exc.response is not None:
            ctx.judge_record.calls.append(("judge_rubric", exc.response))
        return errored("judge_rubric", CAT, str(exc))
    ctx.judge_record.calls.append(("judge_rubric", response))
    ctx.judge_record.rubric = output.model_dump()
    mins = ctx.config.judge.min_scores
    scores = {c: getattr(output, c).score for c in CRITERIA}
    details = {
        "scores": scores,
        "min_scores": mins,
        "rationales": {c: getattr(output, c).rationale for c in CRITERIA},
        "summary": output.summary,
    }
    score = rubric_normalized(output)
    if rubric_passes(output, mins):
        return passed("judge_rubric", CAT, f"scores {scores}", score=score, **details)
    low = {c: s for c, s in scores.items() if s < mins.get(c, 1)}
    return failed("judge_rubric", CAT, f"below minimum: {low}", score=score, **details)


CHECKS = [judge_rubric]
