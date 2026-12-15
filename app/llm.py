"""Model client abstraction used by the assistant and by the eval judge.

``AnthropicClient`` is the production implementation (real Claude). The eval framework
injects other implementations of :class:`ModelClient` (recording, replay, mock) without
changing the assistant's code path.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

FALLBACK_BETA = "server-side-fallback-2026-07-01"
DEFAULT_MODEL = "claude-opus-5-5"
AUTH_HINT = (
    "no usable Claude credentials. Run `ant auth login`, or export ANTHROPIC_API_KEY in your "
    "own shell, then retry. Never commit keys."
)


class ProviderError(RuntimeError):
    """A call that did not produce a scorable response (infra, not model, failure).

    ``kind == "auth"`` is fatal: the runner aborts instead of scoring every case as an error.
    """

    def __init__(self, kind: str, message: str, status_code: int | None = None) -> None:
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.status_code = status_code


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    estimated: bool = False  # True when counts are approximations (mock mode)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "estimated": self.estimated,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Usage:
        return cls(
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            cache_read_input_tokens=int(data.get("cache_read_input_tokens", 0)),
            cache_creation_input_tokens=int(data.get("cache_creation_input_tokens", 0)),
            estimated=bool(data.get("estimated", False)),
        )


@dataclass
class ModelRequest:
    """Provider-neutral request.

    ``system`` is the stable, cacheable part (prompt file); ``user`` is the volatile
    per-question content placed after it.
    """

    purpose: str  # "answer" | "judge_rubric" | "judge_grounding"
    model: str
    system: str
    user: str
    output_schema: dict[str, Any]
    effort: str = "low"
    max_tokens: int = 4000
    metadata: dict[str, Any] = field(default_factory=dict)  # prompt_version, trial, ...


@dataclass
class ModelResponse:
    text: str
    stop_reason: str
    served_model: str
    usage: Usage
    latency_s: float
    refusal_category: str | None = None
    fallback_used: bool = False
    source: str = "anthropic"  # "anthropic" | "mock" | "cassette:<recorded source>"

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "stop_reason": self.stop_reason,
            "served_model": self.served_model,
            "usage": self.usage.to_dict(),
            "latency_s": self.latency_s,
            "refusal_category": self.refusal_category,
            "fallback_used": self.fallback_used,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelResponse:
        return cls(
            text=str(data["text"]),
            stop_reason=str(data["stop_reason"]),
            served_model=str(data["served_model"]),
            usage=Usage.from_dict(data.get("usage", {})),
            latency_s=float(data.get("latency_s", 0.0)),
            refusal_category=data.get("refusal_category"),
            fallback_used=bool(data.get("fallback_used", False)),
            source=str(data.get("source", "anthropic")),
        )


class ModelClient(Protocol):
    #: Human-readable label used in reports, e.g. "live (Claude API)".
    label: str

    def complete(self, request: ModelRequest) -> ModelResponse: ...


def model_from_env(var: str, default: str = DEFAULT_MODEL) -> str:
    return os.environ.get(var) or default


class AnthropicClient:
    """Real Claude via the official ``anthropic`` SDK.

    Request shape (verified against anthropic 2.21):
    * ``client.beta.messages.create`` with ``betas=[FALLBACK_BETA]`` and ``fallbacks="default"``
      so a policy decline is retried server-side on the default fallback model.
    * ``output_config={"format": {"type": "json_schema", ...}, "effort": ...}`` for structured
      output and thinking depth. No ``thinking``/``temperature``/``top_p``/``top_k``/prefill:
      Opus 5.5 thinking is always on and those sampling params are rejected.
    * stable system prompt as a text block with ``cache_control`` (prompt caching); the
      per-question content goes in the user turn after it.
    """

    label = "live (Claude API)"

    def __init__(self, sdk_client: Any | None = None, enable_fallbacks: bool = True) -> None:
        if sdk_client is None:
            import anthropic

            # Credentials: ANTHROPIC_API_KEY or an `ant auth login` profile. The SDK
            # already retries transient errors (max_retries); no retry loop here. The timeout
            # is a per-attempt ceiling so a hung request cannot stall a run indefinitely.
            sdk_client = anthropic.Anthropic(max_retries=3, timeout=120.0)
        self._client = sdk_client
        self.enable_fallbacks = enable_fallbacks

    def build_kwargs(self, request: ModelRequest) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "system": [
                {"type": "text", "text": request.system, "cache_control": {"type": "ephemeral"}}
            ],
            "messages": [{"role": "user", "content": request.user}],
            "output_config": {
                "format": {"type": "json_schema", "schema": request.output_schema},
                "effort": request.effort,
            },
        }
        if self.enable_fallbacks:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    def complete(self, request: ModelRequest) -> ModelResponse:
        import anthropic

        kwargs = self.build_kwargs(request)
        started = time.perf_counter()
        try:
            message = self._client.beta.messages.create(**kwargs)
        except anthropic.RateLimitError as exc:  # most specific first
            raise ProviderError("rate_limited", str(exc), exc.status_code) from exc
        except anthropic.AuthenticationError as exc:
            raise ProviderError("auth", AUTH_HINT, exc.status_code) from exc
        except anthropic.APIStatusError as exc:
            raise ProviderError("api_status", str(exc), exc.status_code) from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError("connection", str(exc)) from exc
        except TypeError as exc:
            # The SDK raises TypeError when no credentials can be resolved at all.
            if "authentication method" in str(exc):
                raise ProviderError("auth", AUTH_HINT) from exc
            raise
        latency = time.perf_counter() - started
        return self.parse_message(message, latency)

    @staticmethod
    def parse_message(message: Any, latency_s: float) -> ModelResponse:
        stop_reason = str(message.stop_reason or "unknown")
        refusal_category: str | None = None
        if stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            refusal_category = getattr(details, "category", None) if details else None
        # Only read text after the stop reason is known: a refusal or a max_tokens stop
        # may carry partial or no JSON.
        text = "".join(
            block.text for block in message.content if getattr(block, "type", None) == "text"
        )
        usage = message.usage
        iterations = getattr(usage, "iterations", None) or []
        fallback_used = any(getattr(it, "type", None) == "fallback_message" for it in iterations)
        return ModelResponse(
            text=text,
            stop_reason=stop_reason,
            served_model=str(message.model),
            usage=Usage(
                input_tokens=int(usage.input_tokens or 0),
                output_tokens=int(usage.output_tokens or 0),
                cache_read_input_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
                cache_creation_input_tokens=int(
                    getattr(usage, "cache_creation_input_tokens", 0) or 0
                ),
            ),
            latency_s=latency_s,
            refusal_category=refusal_category,
            fallback_used=fallback_used,
            source="anthropic",
        )
