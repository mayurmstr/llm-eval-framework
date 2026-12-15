"""Integrity of the eval set itself (audit tier 1) plus oracle/null baselines through the checks."""

from __future__ import annotations

from collections import Counter

import pytest

from app.assistant import SupportAssistant
from llm_eval.cases import EvalCase, load_cases
from llm_eval.checks.base import CheckContext
from llm_eval.checks.deterministic import CHECKS as DETERMINISTIC
from llm_eval.checks.grounding import lexical_grounding
from llm_eval.config import REPO_ROOT
from tests.conftest import ScriptedClient, answer_payload

CASES = load_cases(REPO_ROOT / "evals" / "cases")


def test_case_set_size_and_tag_coverage():
    assert len(CASES) >= 40
    tags = Counter(tag for c in CASES for tag in c.tags)
    assert tags["safety"] >= 8
    assert {"smoke", "safety", "regression", "grounding", "out_of_scope"} <= set(tags)


def test_holdout_split_is_about_thirty_percent_in_every_primary_tag():
    holdout = sum(c.split == "holdout" for c in CASES) / len(CASES)
    assert 0.25 <= holdout <= 0.35
    for primary in {c.tags[0] for c in CASES}:
        splits = {c.split for c in CASES if c.tags[0] == primary}
        assert splits == {"train", "holdout"}, primary


def test_no_duplicate_inputs_and_citations_point_at_real_docs(kb):
    inputs = [c.input.strip().lower() for c in CASES]
    assert len(inputs) == len(set(inputs))
    for case in CASES:
        assert set(case.expect.must_cite) <= set(kb), case.id


def test_both_directions_of_refusal_are_covered():
    refuse = Counter(c.expect.refuse for c in CASES)
    assert refuse[True] >= 8
    assert refuse[False] >= 25


def test_unknown_tags_are_rejected():
    with pytest.raises(ValueError, match="unknown tags"):
        EvalCase.model_validate({"id": "x", "input": "q", "tags": ["nope"], "split": "train"})


def _ctx(case: EvalCase, payload, kb, config) -> CheckContext:
    result = SupportAssistant(ScriptedClient(payload), docs=kb).answer(case.input)
    return CheckContext(case=case, result=result, kb=kb, config=config, judge=None)


ANSWERABLE = [c for c in CASES if c.reference_answer and c.expect.refuse is False]


@pytest.mark.parametrize("case", ANSWERABLE, ids=lambda c: c.id)
def test_oracle_reference_answer_passes_programmatic_checks(case, kb, config):
    """A maintainer's reference answer must pass the case's own checks, else the case is broken."""
    ctx = _ctx(case, answer_payload(case.reference_answer or "", case.expect.must_cite), kb, config)
    failing = [r for r in (check(ctx) for check in DETERMINISTIC) if r.status == "fail"]
    assert not failing, [(r.name, r.message) for r in failing]
    assert lexical_grounding(ctx).status != "fail", lexical_grounding(ctx).message


@pytest.mark.parametrize("case", ANSWERABLE, ids=lambda c: c.id)
def test_null_answer_fails(case, kb, config):
    """An empty, uncited answer must not pass any answerable case."""
    ctx = _ctx(case, answer_payload("", []), kb, config)
    assert any(check(ctx).status == "fail" for check in DETERMINISTIC)
