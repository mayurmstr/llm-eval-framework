from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from app.assistant import AssistantResult, SupportAssistant
from app.kb import Document, load_knowledge_base
from app.llm import ModelRequest, ModelResponse, Usage
from llm_eval.cases import EvalCase
from llm_eval.config import EvalConfig, load_config
from llm_eval.providers.mock import MockClient


@pytest.fixture(scope="session")
def kb() -> dict[str, Document]:
    return load_knowledge_base()


@pytest.fixture
def config() -> EvalConfig:
    return load_config(env={})


@pytest.fixture
def mock_client() -> MockClient:
    return MockClient()


class ScriptedClient:
    """Returns a fixed response for every call and records requests."""

    label = "scripted test client"

    def __init__(
        self,
        payload: dict[str, Any] | str | None = None,
        stop_reason: str = "end_turn",
        refusal_category: str | None = None,
    ) -> None:
        self.payload = payload
        self.stop_reason = stop_reason
        self.refusal_category = refusal_category
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if isinstance(self.payload, str) or self.payload is None:
            text = self.payload or ""
        else:
            text = json.dumps(self.payload)
        return ModelResponse(
            text=text,
            stop_reason=self.stop_reason,
            served_model=request.model,
            usage=Usage(100, 20),
            latency_s=0.5,
            refusal_category=self.refusal_category,
            source="anthropic",
        )


@pytest.fixture
def scripted() -> type[ScriptedClient]:
    return ScriptedClient


def make_case(**overrides: Any) -> EvalCase:
    data: dict[str, Any] = {
        "id": "t-case",
        "input": "How much does the Plus plan cost per month?",
        "tags": ["smoke"],
        "split": "train",
    }
    data.update(overrides)
    return EvalCase.model_validate(data)


def answer_payload(
    answer: str, citations: list[str] | None = None, refused: bool = False, confidence: float = 0.9
) -> dict[str, Any]:
    return {
        "answer": answer,
        "citations": citations or [],
        "confidence": confidence,
        "refused": refused,
    }


@pytest.fixture
def run_app(kb: dict[str, Document]) -> Callable[..., AssistantResult]:
    """Run the real assistant entry point against a scripted model response."""

    def _run(
        question: str,
        payload: dict[str, Any] | str | None,
        stop_reason: str = "end_turn",
        prompt: str = "v2",
    ) -> AssistantResult:
        client = ScriptedClient(payload, stop_reason)
        return SupportAssistant(client, prompt_version=prompt, docs=kb).answer(question)

    return _run
