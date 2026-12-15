"""Run configuration loaded from ``evals/config.yaml``; environment variables override models."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from llm_eval.pricing import DEFAULT_PRICING

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "evals" / "config.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelsConfig(_Strict):
    app: str = "claude-opus-5-5"
    judge: str = "claude-opus-5-5"
    app_effort: str = "low"
    judge_effort: str = "medium"
    max_tokens: int = 4000
    enable_fallbacks: bool = True


class RetrievalConfig(_Strict):
    top_k: int = 3
    min_score: float = 1.0


class JudgeConfig(_Strict):
    enabled: bool = True
    groundedness: bool = True
    min_scores: dict[str, int] = Field(
        default_factory=lambda: {"correctness": 4, "completeness": 3, "tone": 4}
    )


class DefaultsConfig(_Strict):
    min_length: int = 1
    max_length: int = 800


class ThresholdsConfig(_Strict):
    overall: float = 0.8
    tags: dict[str, float] = Field(default_factory=dict)
    checks: dict[str, float] = Field(default_factory=dict)  # by check category


class PerCaseBudget(_Strict):
    max_latency_s: float | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_cost_usd: float | None = None


class PerRunBudget(_Strict):
    max_cost_usd: float | None = None
    max_errors: int = 0


class BudgetsConfig(_Strict):
    per_case: PerCaseBudget = Field(default_factory=PerCaseBudget)
    per_run: PerRunBudget = Field(default_factory=PerRunBudget)


class CompareConfig(_Strict):
    score_drop_threshold: float = 0.15


class CalibrationConfig(_Strict):
    min_pass_agreement: float = 0.8


class EvalConfig(_Strict):
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)
    budgets: BudgetsConfig = Field(default_factory=BudgetsConfig)
    compare: CompareConfig = Field(default_factory=CompareConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    pricing: dict[str, dict[str, float]] = Field(default_factory=lambda: dict(DEFAULT_PRICING))


def load_config(path: Path = DEFAULT_CONFIG_PATH, env: dict[str, str] | None = None) -> EvalConfig:
    env = dict(os.environ) if env is None else env
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    config = EvalConfig.model_validate(data or {})
    overrides = {
        "app": env.get("CLAUDE_MODEL"),
        "judge": env.get("JUDGE_MODEL"),
        "app_effort": env.get("APP_EFFORT"),
        "judge_effort": env.get("JUDGE_EFFORT"),
    }
    for key, value in overrides.items():
        if value:
            setattr(config.models, key, value)
    return config
