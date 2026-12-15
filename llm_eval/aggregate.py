"""Aggregate trial records into pass rates (with intervals), variance stats and a CI gate."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import median
from typing import Any

from llm_eval.checks.base import CATEGORIES
from llm_eval.config import EvalConfig
from llm_eval.runner import RunResult, TrialRecord


def wilson_interval(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a pass rate; (0, 1) when n == 0."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4))


def _rate(passes: int, n: int) -> dict[str, Any]:
    lo, hi = wilson_interval(passes, n)
    return {
        "pass_rate": round(passes / n, 4) if n else None,
        "passed": passes,
        "n": n,
        "ci95": [lo, hi],
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct / 100 * len(ordered)) - 1))
    return round(ordered[idx], 4)


def summarize(run: RunResult) -> dict[str, Any]:
    trials = run.trials
    scored = [t for t in trials if t.status == "scored"]

    by_case: dict[str, list[TrialRecord]] = defaultdict(list)
    for t in trials:
        by_case[t.case_id].append(t)

    case_rows: dict[str, dict[str, Any]] = {}
    for case_id, recs in by_case.items():
        s = [r for r in recs if r.status == "scored"]
        passes = sum(1 for r in s if r.passed)
        case_rows[case_id] = {
            "tags": recs[0].tags,
            "split": recs[0].split,
            "scored": len(s),
            "passed": passes,
            "pass_rate": round(passes / len(s), 4) if s else None,
            "flaky": 0 < passes < len(s),
            "truncated": sum(1 for r in recs if r.status == "truncated"),
            "errors": sum(1 for r in recs if r.status == "error"),
        }

    overall = _rate(sum(1 for t in scored if t.passed), len(scored))

    by_tag: dict[str, dict[str, Any]] = {}
    tags = sorted({tag for t in trials for tag in t.tags})
    for tag in tags:
        sub = [t for t in scored if tag in t.tags]
        by_tag[tag] = _rate(sum(1 for t in sub if t.passed), len(sub))
        by_tag[tag]["cases"] = len({t.case_id for t in sub})

    by_split: dict[str, dict[str, Any]] = {}
    for split in sorted({t.split for t in trials}):
        sub = [t for t in scored if t.split == split]
        by_split[split] = _rate(sum(1 for t in sub if t.passed), len(sub))

    by_category: dict[str, dict[str, Any]] = {}
    by_check: dict[str, dict[str, Any]] = {}
    cat_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    check_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    check_category: dict[str, str] = {}
    for t in scored:
        for c in t.checks:
            if not c.counted:
                continue
            check_category[c.name] = c.category
            for bucket, key in ((cat_counts, c.category), (check_counts, c.name)):
                bucket[key][1] += 1
                bucket[key][0] += c.status == "pass"
    for cat in CATEGORIES:
        if cat in cat_counts:
            by_category[cat] = _rate(*cat_counts[cat])
    for name, (p, n) in sorted(check_counts.items()):
        by_check[name] = {**_rate(p, n), "category": check_category[name]}

    # Variance across repeated trials: pass@k (any trial passes) vs pass^k (all pass).
    k = run.meta.trials
    full = [row for row in case_rows.values() if row["scored"] == k and k > 0]
    variance = {
        "trials": k,
        "pass_at_k": round(sum(1 for r in full if r["passed"] >= 1) / len(full), 4)
        if full
        else None,
        "pass_all_k": round(sum(1 for r in full if r["passed"] == k) / len(full), 4)
        if full
        else None,
        "flaky_cases": sorted(cid for cid, r in case_rows.items() if r["flaky"]),
    }

    latencies = [t.latency_s for t in trials if t.status != "error"]
    app_cost = round(sum(t.cost_usd for t in trials), 6)
    judge_cost = round(sum(t.judge_cost_usd for t in trials), 6)
    n_calls = max(1, len([t for t in trials if t.status != "error"]))
    perf = {
        "tokens_estimated": any(t.usage.get("estimated") for t in trials),
        "input_tokens": sum(int(t.usage.get("input_tokens", 0)) for t in trials),
        "output_tokens": sum(int(t.usage.get("output_tokens", 0)) for t in trials),
        "cache_read_input_tokens": sum(
            int(t.usage.get("cache_read_input_tokens", 0)) for t in trials
        ),
        "judge_input_tokens": sum(int(t.judge_usage.get("input_tokens", 0)) for t in trials),
        "judge_output_tokens": sum(int(t.judge_usage.get("output_tokens", 0)) for t in trials),
        "app_cost_usd": app_cost,
        "judge_cost_usd": judge_cost,
        "total_cost_usd": round(app_cost + judge_cost, 6),
        "app_cost_per_case_usd": round(app_cost / n_calls, 6),
        "latency_p50_s": round(median(latencies), 4) if latencies else 0.0,
        "latency_p95_s": _percentile(latencies, 95),
        "latency_max_s": round(max(latencies), 4) if latencies else 0.0,
    }

    noise_floor = round(1 / math.sqrt(len(scored)), 4) if scored else None
    return {
        "overall": overall,
        "by_tag": by_tag,
        "by_split": by_split,
        "by_category": by_category,
        "by_check": by_check,
        "cases": case_rows,
        "variance": variance,
        "perf": perf,
        "counts": {
            "trials": len(trials),
            "scored": len(scored),
            "truncated": sum(1 for t in trials if t.status == "truncated"),
            "errors": sum(1 for t in trials if t.status == "error"),
            "refused_by_api": sum(1 for t in trials if t.app_status == "refused_by_api"),
        },
        "noise_floor_approx": noise_floor,
    }


def evaluate_gate(summary: dict[str, Any], config: EvalConfig) -> dict[str, Any]:
    """Compare the summary with thresholds and budgets from config. Decides CI pass/fail."""
    rules: list[dict[str, Any]] = []

    def add(
        name: str,
        actual: float | None,
        threshold: float,
        higher_is_better: bool = True,
    ) -> None:
        if actual is None:
            ok = True  # nothing scored for this rule in this run (e.g. tag filtered out)
        else:
            ok = actual >= threshold if higher_is_better else actual <= threshold
        rules.append(
            {
                "rule": name,
                "actual": actual,
                "threshold": threshold,
                "comparison": ">=" if higher_is_better else "<=",
                "passed": ok,
            }
        )

    th = config.thresholds
    add("overall pass rate", summary["overall"]["pass_rate"], th.overall)
    for tag, threshold in sorted(th.tags.items()):
        if tag in summary["by_tag"]:
            add(f"tag:{tag} pass rate", summary["by_tag"][tag]["pass_rate"], threshold)
    for cat, threshold in sorted(th.checks.items()):
        if cat in summary["by_category"]:
            add(f"check:{cat} pass rate", summary["by_category"][cat]["pass_rate"], threshold)
    run_budget = config.budgets.per_run
    if run_budget.max_cost_usd is not None:
        add(
            "run cost (USD)",
            summary["perf"]["total_cost_usd"],
            run_budget.max_cost_usd,
            higher_is_better=False,
        )
    add(
        "errors (infra/grader)",
        summary["counts"]["errors"],
        run_budget.max_errors,
        higher_is_better=False,
    )
    return {"passed": all(r["passed"] for r in rules), "rules": rules}


def finalize(run: RunResult, config: EvalConfig) -> RunResult:
    run.summary = summarize(run)
    run.gate = evaluate_gate(run.summary, config)
    return run
