"""Per-case budgets: latency, tokens and cost of the app call."""

from __future__ import annotations

from llm_eval.checks.base import CheckContext, CheckResult, failed, passed
from llm_eval.pricing import estimate_cost

CAT = "budget"


def budget(ctx: CheckContext) -> CheckResult:
    limits = ctx.config.budgets.per_case
    response = ctx.result.response
    usage = response.usage
    cost = estimate_cost(ctx.result.request.model, usage, ctx.config.pricing)
    measured = {
        "latency_s": round(response.latency_s, 4),
        "input_tokens": usage.input_tokens
        + usage.cache_read_input_tokens
        + usage.cache_creation_input_tokens,
        "output_tokens": usage.output_tokens,
        "cost_usd": cost,
    }
    over = []
    pairs = [
        ("latency_s", limits.max_latency_s),
        ("input_tokens", limits.max_input_tokens),
        ("output_tokens", limits.max_output_tokens),
        ("cost_usd", limits.max_cost_usd),
    ]
    for key, limit in pairs:
        if limit is not None and measured[key] > limit:
            over.append(f"{key} {measured[key]} > {limit}")
    if over:
        return failed("budget", CAT, "; ".join(over), **measured)
    return passed("budget", CAT, "within per-case budget", **measured)


CHECKS = [budget]
