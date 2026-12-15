"""Every eval case as its own pytest test (mock mode, no network, no API key).

`pytest tests/test_evals.py -v` shows one test per (prompt version, case). Seeded failures of
the mock model listed in evals/mock_expectations.yaml are strict xfails: they must keep failing,
which proves the checks still catch them.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import yaml

from app.assistant import SupportAssistant
from llm_eval.cases import load_cases
from llm_eval.config import REPO_ROOT, load_config
from llm_eval.judge import Judge
from llm_eval.providers.mock import MockClient
from llm_eval.runner import evaluate_case

CASES = load_cases(REPO_ROOT / "evals" / "cases")
SEEDED: dict[str, dict[str, str]] = yaml.safe_load(
    (REPO_ROOT / "evals" / "mock_expectations.yaml").read_text()
)
PROMPTS = ("v1", "v2")


def _params() -> Iterator[Any]:
    for prompt in PROMPTS:
        for case in CASES:
            marks = []
            reason = SEEDED.get(prompt, {}).get(case.id)
            if reason:
                marks.append(
                    pytest.mark.xfail(reason=f"seeded mock failure: {reason}", strict=True)
                )
            yield pytest.param(prompt, case, id=f"{prompt}::{case.id}", marks=marks)


@pytest.fixture(scope="module")
def harness(kb):
    config = load_config(env={})
    client = MockClient()
    assistants = {p: SupportAssistant(client, prompt_version=p, docs=kb) for p in PROMPTS}
    judge = Judge(client, config.models.judge, config.models.judge_effort)
    return config, assistants, judge


@pytest.mark.parametrize(("prompt", "case"), list(_params()))
def test_eval_case(prompt, case, harness, kb):
    config, assistants, judge = harness
    record = evaluate_case(case, assistants[prompt], judge, config, kb)
    assert record.status == "scored", record.error
    failing = [f"{c.name}: {c.message}" for c in record.failing_checks]
    assert record.passed, "\n".join(failing)


def test_seeded_expectations_reference_real_cases():
    ids = {c.id for c in CASES}
    for prompt, entries in SEEDED.items():
        assert prompt in PROMPTS
        assert set(entries) <= ids
