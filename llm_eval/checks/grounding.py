"""Groundedness: a cheap lexical check and an LLM-judge claim check."""

from __future__ import annotations

from llm_eval.checks.base import CheckContext, CheckResult, errored, failed, passed, skipped
from llm_eval.judge import JudgeError
from llm_eval.textutil import extract_money, extract_numbers, extract_plan_names

CAT = "grounding"


def lexical_grounding(ctx: CheckContext) -> CheckResult:
    """Every price, number and plan name in the answer must appear in a cited document.

    Figures the user wrote in the question are allowed (e.g. echoing "I was charged twice").
    Crude by design: it catches invented or rounded numbers for free, not paraphrase errors.
    """
    if not ctx.answered:
        return skipped("lexical_grounding", CAT, "no answer to ground (refused or no output)")
    answer = ctx.answer_text
    support = " ".join(d.text for d in ctx.cited_docs()) + " " + ctx.case.input
    claims = {
        "money": (extract_money(answer), extract_money(support)),
        "number": (extract_numbers(answer), extract_numbers(support)),
        "plan": (
            extract_plan_names(answer),
            extract_plan_names(support)
            | {p for p in ("Free", "Plus", "Team", "Business", "Enterprise") if p in support},
        ),
    }
    total = sum(len(found) for found, _ in claims.values())
    unsupported = {kind: sorted(found - ok) for kind, (found, ok) in claims.items() if found - ok}
    if total == 0:
        return passed("lexical_grounding", CAT, "no figures or plan names to verify")
    bad = sum(len(v) for v in unsupported.values())
    score = round(1 - bad / total, 4)
    if unsupported:
        return failed(
            "lexical_grounding",
            CAT,
            f"not found in cited docs: {unsupported}",
            score=score,
            unsupported=unsupported,
        )
    return passed(
        "lexical_grounding", CAT, f"{total} figure(s)/plan name(s) found in cited docs", score=score
    )


def judge_groundedness(ctx: CheckContext) -> CheckResult:
    if ctx.judge is None or not ctx.config.judge.groundedness or not ctx.case.judge:
        return skipped("judge_groundedness", CAT, "judge disabled for this run or case")
    if not ctx.answered:
        return skipped("judge_groundedness", CAT, "no answer to ground (refused or no output)")
    docs = ctx.retrieved_docs()
    try:
        output, response = ctx.judge.groundedness(
            ctx.case.input,
            ctx.answer_text,
            docs,
            metadata={
                "trial": ctx.result.request.metadata.get("trial", 0),
                "prompt_version": ctx.result.prompt_version,
            },
        )
    except JudgeError as exc:
        if exc.response is not None:
            ctx.judge_record.calls.append(("judge_grounding", exc.response))
        return errored("judge_groundedness", CAT, str(exc))
    ctx.judge_record.calls.append(("judge_grounding", response))
    ctx.judge_record.grounding = output.model_dump()
    claims = output.claims
    if not claims:
        return passed("judge_groundedness", CAT, "no factual claims", rationale=output.rationale)
    bad = [c.claim for c in claims if not c.supported]
    score = round(1 - len(bad) / len(claims), 4)
    if bad:
        return failed(
            "judge_groundedness",
            CAT,
            f"{len(bad)}/{len(claims)} claim(s) unsupported",
            score=score,
            unsupported_claims=bad,
            rationale=output.rationale,
        )
    return passed(
        "judge_groundedness",
        CAT,
        f"{len(claims)} claim(s) supported",
        score=score,
        rationale=output.rationale,
    )


CHECKS = [lexical_grounding, judge_groundedness]
