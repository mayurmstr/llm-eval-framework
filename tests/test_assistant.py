from __future__ import annotations

from app.assistant import build_user_turn, load_prompt
from app.schema import ANSWER_JSON_SCHEMA
from tests.conftest import answer_payload


def test_prompt_versions_exist_and_differ():
    assert load_prompt("v1") != load_prompt("v2")


def test_valid_structured_output_is_parsed(run_app):
    result = run_app("How much is Plus?", answer_payload("It is $7.99.", ["pricing"]))
    assert result.status == "ok"
    assert result.answer is not None
    assert result.answer.citations == ["pricing"]
    assert result.retrieved
    assert result.retrieved[0][0] == "pricing"


def test_request_puts_stable_prompt_in_system_and_question_in_user(run_app):
    result = run_app("How much is Plus?", answer_payload("x"))
    req = result.request
    assert req.system == load_prompt("v2")
    assert "<question>\nHow much is Plus?\n</question>" in req.user
    assert '<document id="pricing"' in req.user
    assert req.output_schema is ANSWER_JSON_SCHEMA
    assert req.metadata == {"prompt_version": "v2", "trial": 0}


def test_invalid_json_and_schema_violations_are_invalid_output(run_app):
    assert run_app("q", "not json").status == "invalid_output"
    bad = answer_payload("x") | {"extra": 1}
    assert run_app("q", bad).status == "invalid_output"
    out_of_range = answer_payload("x", confidence=3.0)
    assert run_app("q", out_of_range).status == "invalid_output"


def test_api_refusal_and_truncation_are_not_parsed(run_app):
    refused = run_app("q", "", stop_reason="refusal")
    assert refused.status == "refused_by_api"
    assert refused.answer is None
    truncated = run_app("q", '{"answer": "partial', stop_reason="max_tokens")
    assert truncated.status == "truncated"
    assert truncated.answer is None


def test_schema_requires_every_field_and_forbids_extras():
    assert set(ANSWER_JSON_SCHEMA["required"]) == set(ANSWER_JSON_SCHEMA["properties"])
    assert ANSWER_JSON_SCHEMA["additionalProperties"] is False


def test_user_turn_without_documents_says_so():
    assert "(no relevant documents found)" in build_user_turn("q", [])
