"""Compare two runs (prompt v1 vs v2, or model A vs B) case by case."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any

from llm_eval.runner import RunResult, TrialRecord


def _case_stats(run: RunResult) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[TrialRecord]] = defaultdict(list)
    for t in run.trials:
        grouped[t.case_id].append(t)
    stats: dict[str, dict[str, Any]] = {}
    for case_id, recs in grouped.items():
        scored = [r for r in recs if r.status == "scored"]
        judge_scores = [
            c.score
            for r in scored
            for c in r.checks
            if c.name == "judge_rubric" and c.status in ("pass", "fail") and c.score is not None
        ]
        failing: set[str] = {c.name for r in scored for c in r.checks if c.status == "fail"}
        stats[case_id] = {
            "tags": recs[0].tags,
            "split": recs[0].split,
            "pass_rate": round(sum(1 for r in scored if r.passed) / len(scored), 4)
            if scored
            else None,
            "judge_mean": round(mean(judge_scores), 4) if judge_scores else None,
            "failing_checks": sorted(failing),
            "answer": (scored[0].answer or {}).get("answer") if scored else None,
        }
    return stats


def compare_runs(
    baseline: RunResult,
    candidate: RunResult,
    score_drop_threshold: float,
) -> dict[str, Any]:
    base, cand = _case_stats(baseline), _case_stats(candidate)
    rows = []
    for case_id in sorted(set(base) | set(cand)):
        b, c = base.get(case_id), cand.get(case_id)
        if b is None or c is None:
            rows.append(
                {
                    "case_id": case_id,
                    "status": "added" if b is None else "removed",
                    "tags": (c or b or {}).get("tags", []),
                }
            )
            continue
        b_pass = b["pass_rate"] is not None and b["pass_rate"] >= 0.5
        c_pass = c["pass_rate"] is not None and c["pass_rate"] >= 0.5
        delta = None
        if b["judge_mean"] is not None and c["judge_mean"] is not None:
            delta = round(c["judge_mean"] - b["judge_mean"], 4)
        if b_pass and not c_pass:
            status = "regressed"
        elif c_pass and not b_pass:
            status = "fixed"
        elif delta is not None and delta < -score_drop_threshold:
            status = "score_drop"
        else:
            status = "unchanged_pass" if c_pass else "unchanged_fail"
        rows.append(
            {
                "case_id": case_id,
                "tags": c["tags"],
                "split": c["split"],
                "status": status,
                "baseline_pass_rate": b["pass_rate"],
                "candidate_pass_rate": c["pass_rate"],
                "baseline_judge": b["judge_mean"],
                "candidate_judge": c["judge_mean"],
                "judge_delta": delta,
                "newly_failing_checks": sorted(set(c["failing_checks"]) - set(b["failing_checks"])),
                "newly_passing_checks": sorted(set(b["failing_checks"]) - set(c["failing_checks"])),
                "baseline_answer": b["answer"],
                "candidate_answer": c["answer"],
            }
        )

    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[row["status"]] += 1

    def _rate(run: RunResult, key: str, sub: str) -> float | None:
        value = run.summary.get(key, {}).get(sub, {}).get("pass_rate")
        return None if value is None else float(value)

    tags = sorted(
        set(baseline.summary.get("by_tag", {})) | set(candidate.summary.get("by_tag", {}))
    )
    tag_table = []
    for tag in ["(overall)", *tags]:
        if tag == "(overall)":
            b_rate = baseline.summary["overall"]["pass_rate"]
            c_rate = candidate.summary["overall"]["pass_rate"]
        else:
            b_rate, c_rate = _rate(baseline, "by_tag", tag), _rate(candidate, "by_tag", tag)
        tag_table.append(
            {
                "tag": tag,
                "baseline": b_rate,
                "candidate": c_rate,
                "delta": round(c_rate - b_rate, 4)
                if b_rate is not None and c_rate is not None
                else None,
            }
        )
    perf_keys = (
        "total_cost_usd",
        "app_cost_per_case_usd",
        "latency_p50_s",
        "latency_p95_s",
        "input_tokens",
        "output_tokens",
    )
    perf = {
        k: {"baseline": baseline.summary["perf"][k], "candidate": candidate.summary["perf"][k]}
        for k in perf_keys
    }
    return {
        "baseline": baseline.meta.model_dump(),
        "candidate": candidate.meta.model_dump(),
        "score_drop_threshold": score_drop_threshold,
        "counts": dict(counts),
        "regressions": [r["case_id"] for r in rows if r["status"] in ("regressed", "score_drop")],
        "fixes": [r["case_id"] for r in rows if r["status"] == "fixed"],
        "tag_table": tag_table,
        "perf": perf,
        "rows": rows,
    }
