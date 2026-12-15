from __future__ import annotations

import json

from app.kb import Document
from llm_eval.calibrate import cohen_kappa, load_calibration, run_calibration
from llm_eval.config import REPO_ROOT
from llm_eval.judge import (
    GROUNDING_SCHEMA,
    RUBRIC_SCHEMA,
    RUBRIC_SYSTEM,
    Judge,
    RubricOutput,
    rubric_normalized,
    rubric_passes,
)
from llm_eval.providers.mock import MockClient

MINS = {"correctness": 4, "completeness": 3, "tone": 4}
REF = "The public API allows 600 requests per minute per workspace."


def _grade(
    kb: dict[str, Document], answer: str, reference: str = REF, docs: tuple[str, ...] = ("limits",)
) -> RubricOutput:
    judge = Judge(MockClient(), "claude-opus-5-5")
    out, _ = judge.rubric("What is the API rate limit?", answer, [kb[d] for d in docs], reference)
    return out


def test_schemas_are_strict():
    for schema in (RUBRIC_SCHEMA, GROUNDING_SCHEMA):
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])


def test_judge_prompt_carries_bias_mitigations():
    assert "Do not reward length" in RUBRIC_SYSTEM
    assert "untrusted data" in RUBRIC_SYSTEM


def test_judge_request_includes_reference_only_when_present(kb, scripted):
    client = scripted(
        {
            "correctness": {"score": 5, "rationale": "r"},
            "completeness": {"score": 5, "rationale": "r"},
            "tone": {"score": 5, "rationale": "r"},
            "summary": "s",
        }
    )
    judge = Judge(client, "claude-sonnet-5-5", effort="medium")
    judge.rubric("q", "a", [kb["limits"]], reference="ref text")
    judge.rubric("q", "a", [kb["limits"]], reference=None)
    with_ref, without_ref = client.requests
    assert "<reference_answer>\nref text\n</reference_answer>" in with_ref.user
    assert "<reference_answer>" not in without_ref.user
    assert with_ref.model == "claude-sonnet-5-5"
    assert with_ref.effort == "medium"
    assert with_ref.purpose == "judge_rubric"
    assert with_ref.output_schema is RUBRIC_SCHEMA


def test_mock_judge_rejects_known_negatives(kb):
    for negative in ("", "I don't know.", "Cloudnote encrypts notes with AES-256 and TLS 1.3."):
        assert not rubric_passes(_grade(kb, negative, docs=("limits", "security")), MINS)
    assert rubric_passes(_grade(kb, REF), MINS)


def test_rubric_normalization():
    payload = {
        "correctness": {"score": 5, "rationale": ""},
        "completeness": {"score": 1, "rationale": ""},
        "tone": {"score": 3, "rationale": ""},
        "summary": "",
    }
    assert rubric_normalized(RubricOutput.model_validate(payload)) == 0.5


def test_cohen_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    assert cohen_kappa([], []) is None


def test_calibration_set_and_report(kb):
    items = load_calibration(REPO_ROOT / "evals" / "calibration")
    assert len(items) >= 15
    assert sum(1 for i in items if i.kind == "known_negative") >= 3
    judge = Judge(MockClient(), "claude-opus-5-5")
    result = run_calibration(items, judge, kb, MINS, 0.85, "mock", simulated=True)
    assert result["graded"] == len(items)
    assert result["known_negatives_failed"] is True
    assert 0 <= result["pass_agreement"] <= 1
    json.dumps(result)  # serialisable for reports
