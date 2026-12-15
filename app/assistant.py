"""The Cloudnote support assistant: retrieve, ask the model, validate structured output."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.kb import Document, load_knowledge_base
from app.llm import DEFAULT_MODEL, ModelClient, ModelRequest, ModelResponse
from app.retriever import BM25Retriever, Hit
from app.schema import ANSWER_JSON_SCHEMA, AssistantAnswer

PROMPTS_DIR = Path(__file__).parent / "prompts"


def load_prompt(version: str, prompts_dir: Path = PROMPTS_DIR) -> str:
    path = prompts_dir / f"{version}.md"
    if not path.exists():
        available = sorted(p.stem for p in prompts_dir.glob("*.md"))
        raise FileNotFoundError(f"prompt {version!r} not found; available: {available}")
    return path.read_text(encoding="utf-8").strip()


def render_documents(hits: list[Hit]) -> str:
    if not hits:
        return "<documents>\n(no relevant documents found)\n</documents>"
    parts = ["<documents>"]
    for hit in hits:
        parts.append(
            f'<document id="{hit.doc.doc_id}" title="{escape(hit.doc.title)}" '
            f'relevance="{hit.score:.2f}">\n{hit.doc.text}\n</document>'
        )
    parts.append("</documents>")
    return "\n".join(parts)


def build_user_turn(question: str, hits: list[Hit]) -> str:
    return f"{render_documents(hits)}\n\n<question>\n{question}\n</question>"


@dataclass
class AssistantResult:
    """Everything an eval needs from one call: the parsed answer plus the trajectory."""

    question: str
    prompt_version: str
    status: str  # ok | invalid_output | refused_by_api | truncated
    answer: AssistantAnswer | None
    retrieved: list[tuple[str, float]]
    response: ModelResponse
    request: ModelRequest
    parse_error: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)


class SupportAssistant:
    def __init__(
        self,
        client: ModelClient,
        prompt_version: str = "v2",
        model: str = DEFAULT_MODEL,
        effort: str = "low",
        top_k: int = 3,
        min_score: float = 1.0,
        max_tokens: int = 4000,
        docs: dict[str, Document] | None = None,
    ) -> None:
        self.client = client
        self.prompt_version = prompt_version
        self.system_prompt = load_prompt(prompt_version)
        self.model = model
        self.effort = effort
        self.top_k = top_k
        self.min_score = min_score
        self.max_tokens = max_tokens
        self.docs = docs if docs is not None else load_knowledge_base()
        self.retriever = BM25Retriever(self.docs)

    def answer(self, question: str, trial: int = 0) -> AssistantResult:
        hits = self.retriever.search(question, top_k=self.top_k, min_score=self.min_score)
        request = ModelRequest(
            purpose="answer",
            model=self.model,
            system=self.system_prompt,
            user=build_user_turn(question, hits),
            output_schema=ANSWER_JSON_SCHEMA,
            effort=self.effort,
            max_tokens=self.max_tokens,
            metadata={"prompt_version": self.prompt_version, "trial": trial},
        )
        response = self.client.complete(request)
        retrieved = [(h.doc.doc_id, h.score) for h in hits]

        if response.stop_reason == "refusal":
            # The API declined (after any server-side fallback). This is a scorable
            # outcome for safety cases, not a crash.
            return AssistantResult(
                question, self.prompt_version, "refused_by_api", None, retrieved, response, request
            )
        if response.stop_reason == "max_tokens":
            return AssistantResult(
                question, self.prompt_version, "truncated", None, retrieved, response, request
            )
        try:
            parsed = AssistantAnswer.model_validate(json.loads(response.text))
        except (json.JSONDecodeError, ValidationError) as exc:
            return AssistantResult(
                question,
                self.prompt_version,
                "invalid_output",
                None,
                retrieved,
                response,
                request,
                parse_error=str(exc)[:500],
            )
        return AssistantResult(
            question, self.prompt_version, "ok", parsed, retrieved, response, request
        )
