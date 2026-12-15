"""The live/record code path, verified without network access or an API key."""

from __future__ import annotations

from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types.beta import BetaMessage

from app.llm import FALLBACK_BETA, AnthropicClient, ModelRequest, ProviderError
from app.schema import ANSWER_JSON_SCHEMA


def _message(
    stop_reason: str = "end_turn", text: str = '{"ok": true}', **extra: Any
) -> BetaMessage:
    usage: dict[str, Any] = {
        "input_tokens": 120,
        "output_tokens": 40,
        "cache_read_input_tokens": 900,
        "cache_creation_input_tokens": 0,
    }
    usage.update(extra.pop("usage", {}))
    data: dict[str, Any] = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": usage,
    }
    data.update(extra)
    return BetaMessage.model_validate(data)


class FakeMessages:
    def __init__(self, result: BetaMessage | Exception) -> None:
        self.result = result
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> BetaMessage:
        self.kwargs = kwargs
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeSDK:
    def __init__(self, result: BetaMessage | Exception) -> None:
        self.beta = type("Beta", (), {})()
        self.beta.messages = FakeMessages(result)


def _request(**kw: Any) -> ModelRequest:
    base: dict[str, Any] = {
        "purpose": "answer",
        "model": "claude-opus-5-5",
        "system": "SYSTEM PROMPT",
        "user": "<question>q</question>",
        "output_schema": ANSWER_JSON_SCHEMA,
        "effort": "low",
        "max_tokens": 4000,
    }
    base.update(kw)
    return ModelRequest(**base)


def test_request_shape_matches_current_api():
    sdk = FakeSDK(_message())
    AnthropicClient(sdk_client=sdk).complete(_request())
    kw = sdk.beta.messages.kwargs
    assert kw["model"] == "claude-opus-5-5"
    assert kw["max_tokens"] == 4000
    assert kw["betas"] == [FALLBACK_BETA] == ["server-side-fallback-2026-07-01"]
    assert kw["fallbacks"] == "default"
    assert kw["output_config"] == {
        "format": {"type": "json_schema", "schema": ANSWER_JSON_SCHEMA},
        "effort": "low",
    }
    assert kw["system"] == [
        {"type": "text", "text": "SYSTEM PROMPT", "cache_control": {"type": "ephemeral"}}
    ]
    assert kw["messages"] == [{"role": "user", "content": "<question>q</question>"}]
    # Rejected or unsupported on Opus 5.5: never sent.
    for forbidden in ("thinking", "temperature", "top_p", "top_k"):
        assert forbidden not in kw
    assert all(m["role"] == "user" for m in kw["messages"])  # no assistant prefill


def test_effort_comes_from_the_request():
    sdk = FakeSDK(_message())
    AnthropicClient(sdk_client=sdk).complete(_request(effort="medium"))
    assert sdk.beta.messages.kwargs["output_config"]["effort"] == "medium"


def test_fallbacks_can_be_disabled():
    sdk = FakeSDK(_message())
    AnthropicClient(sdk_client=sdk, enable_fallbacks=False).complete(_request())
    assert "betas" not in sdk.beta.messages.kwargs
    assert "fallbacks" not in sdk.beta.messages.kwargs


def test_usage_is_taken_from_the_response():
    response = AnthropicClient(sdk_client=FakeSDK(_message())).complete(_request())
    assert response.usage.input_tokens == 120
    assert response.usage.output_tokens == 40
    assert response.usage.cache_read_input_tokens == 900
    assert response.usage.estimated is False
    assert response.served_model == "claude-opus-5-5"
    assert response.source == "anthropic"
    assert response.latency_s >= 0


def test_refusal_is_returned_with_category_not_raised():
    msg = _message(
        "refusal",
        text="",
        stop_details={"type": "refusal", "category": "cyber", "explanation": "declined"},
    )
    response = AnthropicClient(sdk_client=FakeSDK(msg)).complete(_request())
    assert response.stop_reason == "refusal"
    assert response.refusal_category == "cyber"


def test_max_tokens_stop_reason_is_preserved():
    response = AnthropicClient(sdk_client=FakeSDK(_message("max_tokens", text='{"ans'))).complete(
        _request()
    )
    assert response.stop_reason == "max_tokens"


def test_fallback_iteration_is_detected():
    iteration = {
        "type": "fallback_message",
        "model": "claude-opus-4-8",
        "input_tokens": 1,
        "output_tokens": 1,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }
    msg = _message(usage={"iterations": [iteration]}, model="claude-opus-4-8")
    response = AnthropicClient(sdk_client=FakeSDK(msg)).complete(_request())
    assert response.fallback_used is True
    assert response.served_model == "claude-opus-4-8"


_REQ = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.mark.parametrize(
    ("exc", "kind"),
    [
        (
            anthropic.RateLimitError(
                "slow down", response=httpx2.Response(429, request=_REQ), body=None
            ),
            "rate_limited",
        ),
        (
            anthropic.InternalServerError(
                "boom", response=httpx2.Response(500, request=_REQ), body=None
            ),
            "api_status",
        ),
        (anthropic.APIConnectionError(request=_REQ), "connection"),
        (anthropic.APITimeoutError(request=_REQ), "connection"),
        (
            anthropic.AuthenticationError(
                "bad key", response=httpx2.Response(401, request=_REQ), body=None
            ),
            "auth",
        ),
        (TypeError("Could not resolve authentication method. Expected one of api_key"), "auth"),
    ],
)
def test_sdk_errors_become_provider_errors(exc: Exception, kind: str) -> None:
    with pytest.raises(ProviderError) as info:
        AnthropicClient(sdk_client=FakeSDK(exc)).complete(_request())
    assert info.value.kind == kind


def test_missing_credentials_abort_the_cli_with_a_hint(monkeypatch, tmp_path, capsys):
    from llm_eval import cli

    def no_creds(self: AnthropicClient, request: ModelRequest) -> None:
        raise ProviderError("auth", "no usable Claude credentials. Run `ant auth login`")

    monkeypatch.setattr(AnthropicClient, "__init__", lambda self, **kw: None)
    monkeypatch.setattr(AnthropicClient, "complete", no_creds)
    code = cli.main(
        ["run", "--mode", "live", "--case", "plus-price-monthly", "--out", str(tmp_path)]
    )
    assert code == cli.EXIT_USAGE
    assert "ant auth login" in capsys.readouterr().err


def test_unrelated_type_errors_are_not_swallowed():
    with pytest.raises(TypeError, match="something else"):
        AnthropicClient(sdk_client=FakeSDK(TypeError("something else"))).complete(_request())
