"""Run eval cases through the real assistant entry point and grade every trial."""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.assistant import SupportAssistant
from app.kb import Document, load_knowledge_base
from app.llm import ModelClient, ProviderError, Usage
from llm_eval.cases import EvalCase
from llm_eval.checks import ALL_CHECKS, CheckContext, CheckResult
from llm_eval.config import REPO_ROOT, EvalConfig
from llm_eval.judge import Judge
from llm_eval.pricing import estimate_cost

TrialStatus = Literal["scored", "truncated", "error"]


class TrialRecord(BaseModel):
    case_id: str
    trial: int
    tags: list[str]
    split: str
    input: str
    reference_answer: str | None = None
    expect: dict[str, Any] = Field(default_factory=dict)
    status: TrialStatus
    passed: bool | None = None  # None when not scored (truncated / error)
    error: str | None = None
    app_status: str | None = None  # ok | invalid_output | refused_by_api | truncated
    answer: dict[str, Any] | None = None
    raw_text: str | None = None
    user_turn: str | None = None  # exact user message sent (retrieved docs + question)
    system_prompt_version: str | None = None
    retrieved: list[tuple[str, float]] = Field(default_factory=list)
    stop_reason: str | None = None
    refusal_category: str | None = None
    served_model: str | None = None
    fallback_used: bool = False
    response_source: str | None = None
    latency_s: float = 0.0
    usage: dict[str, Any] = Field(default_factory=dict)
    cost_usd: float = 0.0
    judge_usage: dict[str, Any] = Field(default_factory=dict)
    judge_cost_usd: float = 0.0
    judge_latency_s: float = 0.0
    judge: dict[str, Any] = Field(default_factory=dict)
    checks: list[CheckResult] = Field(default_factory=list)

    @property
    def failing_checks(self) -> list[CheckResult]:
        return [c for c in self.checks if c.status == "fail"]


class RunMeta(BaseModel):
    run_id: str
    created_at: str
    mode: str
    mode_label: str
    simulated: bool  # True when any response came from the mock model (directly or replayed)
    response_sources: list[str]
    app_model: str
    judge_model: str
    app_effort: str
    judge_effort: str
    prompt_version: str
    trials: int
    split: str
    tags: list[str]
    case_count: int
    git_sha: str | None = None


class RunResult(BaseModel):
    meta: RunMeta
    trials: list[TrialRecord]
    summary: dict[str, Any] = Field(default_factory=dict)
    gate: dict[str, Any] = Field(default_factory=dict)


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except OSError:
        return None
    return out.stdout.strip() or None


def _sum_usage(usages: list[Usage]) -> Usage:
    total = Usage(estimated=any(u.estimated for u in usages))
    for u in usages:
        total.input_tokens += u.input_tokens
        total.output_tokens += u.output_tokens
        total.cache_read_input_tokens += u.cache_read_input_tokens
        total.cache_creation_input_tokens += u.cache_creation_input_tokens
    return total


def evaluate_case(
    case: EvalCase,
    assistant: SupportAssistant,
    judge: Judge | None,
    config: EvalConfig,
    kb: dict[str, Document],
    trial: int = 0,
) -> TrialRecord:
    """One (case, trial): call the app's real entry point, then run every check."""
    base: dict[str, Any] = {
        "case_id": case.id,
        "trial": trial,
        "tags": case.tags,
        "split": case.split,
        "input": case.input,
        "reference_answer": case.reference_answer,
        "expect": case.expect.model_dump(),
    }
    try:
        result = assistant.answer(case.input, trial=trial)
    except ProviderError as exc:  # infra failure: recorded, never scored as a model failure
        if exc.kind == "auth":
            raise
        return TrialRecord(**base, status="error", error=f"app call failed: {exc}")

    response = result.response
    cost = estimate_cost(result.request.model, response.usage, config.pricing)
    record = TrialRecord(
        **base,
        status="scored",
        app_status=result.status,
        answer=result.answer.model_dump() if result.answer else None,
        raw_text=response.text,
        user_turn=result.request.user,
        system_prompt_version=result.prompt_version,
        retrieved=result.retrieved,
        stop_reason=response.stop_reason,
        refusal_category=response.refusal_category,
        served_model=response.served_model,
        fallback_used=response.fallback_used,
        response_source=response.source,
        latency_s=round(response.latency_s, 6),
        usage=response.usage.to_dict(),
        cost_usd=cost,
    )
    if result.status == "truncated":
        # Clipped by max_tokens: counted and shown, never averaged in as a wrong answer.
        record.status = "truncated"
        return record
    if (
        response.source == "anthropic"
        and not response.fallback_used
        and not response.served_model.startswith(result.request.model)
    ):
        record.status = "error"
        record.error = (
            f"served model {response.served_model!r} != requested "
            f"{result.request.model!r} without a recorded fallback"
        )
        return record

    ctx = CheckContext(case=case, result=result, kb=kb, config=config, judge=judge)
    record.checks = [check(ctx) for check in ALL_CHECKS]

    judge_responses = [resp for _, resp in ctx.judge_record.calls]
    if judge_responses and judge is not None:
        judge_usage = _sum_usage([r.usage for r in judge_responses])
        record.judge_usage = judge_usage.to_dict()
        record.judge_cost_usd = estimate_cost(judge.model, judge_usage, config.pricing)
        record.judge_latency_s = round(sum(r.latency_s for r in judge_responses), 6)
    record.judge = {"rubric": ctx.judge_record.rubric, "grounding": ctx.judge_record.grounding}

    errors = [c for c in record.checks if c.status == "error"]
    if errors:  # a grader failure is not a model failure
        record.status = "error"
        record.error = "; ".join(f"{c.name}: {c.message}" for c in errors)
        return record
    record.passed = all(c.status != "fail" for c in record.checks)
    return record


def run_eval(
    cases: list[EvalCase],
    app_client: ModelClient,
    judge_client: ModelClient | None,
    config: EvalConfig,
    prompt_version: str,
    mode: str,
    trials: int = 1,
    split: str = "all",
    tags: list[str] | None = None,
    concurrency: int = 4,
) -> RunResult:
    kb = load_knowledge_base()
    assistant = SupportAssistant(
        app_client,
        prompt_version=prompt_version,
        model=config.models.app,
        effort=config.models.app_effort,
        top_k=config.retrieval.top_k,
        min_score=config.retrieval.min_score,
        max_tokens=config.models.max_tokens,
        docs=kb,
    )
    judge = None
    if judge_client is not None and config.judge.enabled:
        judge = Judge(
            judge_client, config.models.judge, config.models.judge_effort, config.models.max_tokens
        )

    jobs = [(case, t) for case in cases for t in range(trials)]

    def _one(job: tuple[EvalCase, int]) -> TrialRecord:
        case, t = job
        return evaluate_case(case, assistant, judge, config, kb, trial=t)

    # pool.map preserves input order. A CassetteMissingError propagates and aborts the
    # run: replay must fail loudly, never degrade to another mode.
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        records = list(pool.map(_one, jobs))

    sources = sorted({r.response_source for r in records if r.response_source})
    simulated = any("mock" in s for s in sources) or mode == "mock"
    labels = {
        "mock": "mock (deterministic simulator, NOT Claude)",
        "live": "live (Claude API)",
        "record": "record (live Claude API, saving cassettes)",
        "replay": "replay (cassettes)",
    }
    label = labels.get(mode, mode)
    if mode == "replay":
        label += " recorded from " + (
            ", ".join(s.removeprefix("cassette:") for s in sources) or "unknown"
        )
    now = datetime.now(UTC)
    meta = RunMeta(
        run_id=f"{prompt_version}-{mode}-{now.strftime('%Y%m%dT%H%M%SZ')}",
        created_at=now.isoformat(timespec="seconds"),
        mode=mode,
        mode_label=label,
        simulated=simulated,
        response_sources=sources,
        app_model=config.models.app,
        judge_model=config.models.judge,
        app_effort=config.models.app_effort,
        judge_effort=config.models.judge_effort,
        prompt_version=prompt_version,
        trials=trials,
        split=split,
        tags=tags or [],
        case_count=len(cases),
        git_sha=_git_sha(),
    )
    return RunResult(meta=meta, trials=records)
