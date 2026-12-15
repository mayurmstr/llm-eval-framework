"""Structured output contract of the assistant."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AssistantAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    citations: list[str]
    confidence: float = Field(ge=0.0, le=1.0)
    refused: bool


# Sent to the API as output_config.format. Every field is required and no extra keys are
# allowed; numeric bounds are enforced again by the Pydantic model above.
ANSWER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
        "refused": {"type": "boolean"},
    },
    "required": ["answer", "citations", "confidence", "refused"],
    "additionalProperties": False,
}
