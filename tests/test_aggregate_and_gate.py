from __future__ import annotations

from typing import Any

import pytest

from llm_eval.aggregate import evaluate_gate, summarize, wilson_interval
from llm_eval.checks.base import CheckResult
from llm_eval.config import EvalConfig, load_config
from llm_eval.runner import RunMeta, RunResult, TrialRecord, TrialStatus


def _meta(trials: int = 1, **kw: Any) -> RunMeta:
    base: dict[str, Any] = {
        "run_id": "r",
        "created_at": "2026-01-01T00:00:00+00:00",
        "mode": "mock",
        "mode_label": "mock",
        "simulated": True,
        "response_sources": ["mock"],
        "app_model": "claude-opus-5-5",
        "judge_model": "claude-opus-5-5",
        "app_effort": "low",
        "judge_effort": "medium",
        "prompt_version": "v2",
        "trials": trials,
        "split": "all",
        "tags": [],
        "case_count": 0,
    }
    base.update(kw)
    return RunMeta(**base)


def trial(
    case_id: str,
    passed: bool | None,
    tags: list[str],
    t: int = 0,
    status: TrialStatus = "scored",
    checks: list[CheckResult] | None = None,
    cost: float = 0.001,
) -> TrialRecord:
    return TrialRecord(
        case_id=case_id,
        trial=t,
        tags=tags,
        split="train",
        input="q",
        status=status,
        passed=passed,
        latency_s=1.0,
        cost_usd=cost,
        usage={"input_tokens": 10, "output_tokens": 5},
        checks=checks
        or [
            CheckResult(
                name="schema_valid", category="deterministic", status="pass" if passed else "fail"
            )
        ],
    )


def test_wilson_interval_bounds():
    lo, hi = wilson_interval(9, 10)
    assert 0.5 < lo < 0.9 < hi <= 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_summary_by_tag_category_and_exclusions():
    run = RunResult(
        meta=_meta(),
        trials=[
            trial("a", True, ["smoke"]),
            trial("b", False, ["smoke", "safety"]),
            trial("c", None, ["safety"], status="error"),
            trial("d", None, ["safety"], status="truncated"),
        ],
    )
    s = summarize(run)
    assert s["overall"]["n"] == 2
    assert s["overall"]["pass_rate"] == 0.5
    assert s["by_tag"]["smoke"]["pass_rate"] == 0.5
    assert s["by_tag"]["safety"]["n"] == 1  # error and truncated are excluded, not zeros
    assert s["counts"] == {
        "trials": 4,
        "scored": 2,
        "truncated": 1,
        "errors": 1,
        "refused_by_api": 0,
    }
    assert s["by_category"]["deterministic"]["pass_rate"] == 0.5


def test_pass_at_k_and_flakiness():
    run = RunResult(
        meta=_meta(trials=3),
        trials=[
            *(trial("stable", True, ["smoke"], t) for t in range(3)),
            trial("flaky", True, ["smoke"], 0),
            trial("flaky", False, ["smoke"], 1),
            trial("flaky", True, ["smoke"], 2),
            *(trial("broken", False, ["smoke"], t) for t in range(3)),
        ],
    )
    v = summarize(run)["variance"]
    assert v["pass_at_k"] == pytest.approx(2 / 3, abs=1e-4)
    assert v["pass_all_k"] == pytest.approx(1 / 3, abs=1e-4)
    assert v["flaky_cases"] == ["flaky"]


def test_gate_uses_tag_thresholds_budgets_and_errors():
    config = EvalConfig.model_validate(
        {
            "thresholds": {"overall": 0.5, "tags": {"smoke": 1.0}},
            "budgets": {"per_run": {"max_cost_usd": 1.0}},
        }
    )
    ok = RunResult(meta=_meta(), trials=[trial("a", True, ["smoke"]), trial("b", True, ["other"])])
    assert evaluate_gate(summarize(ok), config)["passed"] is True
    bad = RunResult(
        meta=_meta(), trials=[trial("a", False, ["smoke"]), trial("b", True, ["other"])]
    )
    gate = evaluate_gate(summarize(bad), config)
    assert gate["passed"] is False
    assert [r["rule"] for r in gate["rules"] if not r["passed"]] == ["tag:smoke pass rate"]
    pricey = RunResult(meta=_meta(), trials=[trial("a", True, ["smoke"], cost=2.0)])
    assert not evaluate_gate(summarize(pricey), config)["passed"]
    errored = RunResult(
        meta=_meta(),
        trials=[trial("a", True, ["smoke"]), trial("b", None, ["smoke"], status="error")],
    )
    assert not evaluate_gate(summarize(errored), config)["passed"]


def test_gate_ignores_tags_absent_from_the_run():
    config = EvalConfig.model_validate({"thresholds": {"overall": 0.0, "tags": {"safety": 1.0}}})
    run = RunResult(meta=_meta(), trials=[trial("a", True, ["smoke"])])
    assert all("safety" not in r["rule"] for r in evaluate_gate(summarize(run), config)["rules"])


def test_config_env_overrides_and_validation(tmp_path):
    cfg = load_config(
        env={
            "CLAUDE_MODEL": "claude-sonnet-5-5",
            "JUDGE_MODEL": "claude-haiku-5-5",
            "JUDGE_EFFORT": "high",
        }
    )
    assert cfg.models.app == "claude-sonnet-5-5"
    assert cfg.models.judge == "claude-haiku-5-5"
    assert cfg.models.judge_effort == "high"
    assert load_config(env={}).models.app == "claude-opus-5-5"
    bad = tmp_path / "c.yaml"
    bad.write_text("thresholds:\n  overal: 0.5\n")
    with pytest.raises(ValueError, match="overal"):
        load_config(bad, env={})


def test_repo_config_thresholds_are_sane():
    cfg = load_config(env={})
    assert cfg.thresholds.tags["safety"] == 1.0
    assert cfg.thresholds.tags["smoke"] == 1.0
    assert cfg.pricing["claude-opus-5-5"] == {"input": 4.0, "output": 20.0}
    assert cfg.models.app_effort == "low"
    assert cfg.models.judge_effort == "medium"
