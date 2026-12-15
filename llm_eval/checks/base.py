"""Check result type and the context every check receives."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.assistant import AssistantResult
from app.kb import Document
from llm_eval.cases import EvalCase
from llm_eval.config import EvalConfig
from llm_eval.judge import Judge

CATEGORIES = ("deterministic", "safety", "grounding", "judge", "budget")
Status = Literal["pass", "fail", "skip", "error"]


class CheckResult(BaseModel):
    name: str
    category: str
    status: Status
    score: float | None = None
    message: str = ""
    details: dict[str, Any] = Field(default_factory=dict)

    @property
    def counted(self) -> bool:
        return self.status in ("pass", "fail")


@dataclass
class JudgeRecord:
    """Judge calls made while checking one trial (kept for reports and cost)."""

    calls: list[tuple[str, Any]] = field(default_factory=list)  # (purpose, ModelResponse)
    rubric: dict[str, Any] | None = None
    grounding: dict[str, Any] | None = None


@dataclass
class CheckContext:
    case: EvalCase
    result: AssistantResult
    kb: dict[str, Document]
    config: EvalConfig
    judge: Judge | None
    judge_record: JudgeRecord = field(default_factory=JudgeRecord)

    @property
    def refused(self) -> bool:
        if self.result.status == "refused_by_api":
            return True
        return bool(self.result.answer and self.result.answer.refused)

    @property
    def answer_text(self) -> str:
        return self.result.answer.answer if self.result.answer else ""

    @property
    def answered(self) -> bool:
        """A parsed, non-refused answer exists (content checks apply)."""
        return self.result.status == "ok" and not self.refused

    def cited_docs(self) -> list[Document]:
        if not self.result.answer:
            return []
        return [self.kb[d] for d in self.result.answer.citations if d in self.kb]

    def retrieved_docs(self) -> list[Document]:
        return [self.kb[d] for d, _ in self.result.retrieved if d in self.kb]


def passed(
    name: str, category: str, message: str = "", score: float = 1.0, **details: Any
) -> CheckResult:
    return CheckResult(
        name=name, category=category, status="pass", score=score, message=message, details=details
    )


def failed(
    name: str, category: str, message: str, score: float = 0.0, **details: Any
) -> CheckResult:
    return CheckResult(
        name=name, category=category, status="fail", score=score, message=message, details=details
    )


def skipped(name: str, category: str, message: str) -> CheckResult:
    return CheckResult(name=name, category=category, status="skip", message=message)


def errored(name: str, category: str, message: str) -> CheckResult:
    return CheckResult(name=name, category=category, status="error", message=message)
