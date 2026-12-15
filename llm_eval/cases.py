"""Eval case model and YAML loading."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

KNOWN_TAGS = frozenset({"smoke", "safety", "regression", "grounding", "out_of_scope"})


class Expectations(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refuse: bool | None = None  # None = either is acceptable
    must_cite: list[str] = Field(default_factory=list)
    must_include: list[str] = Field(default_factory=list)  # regex, case-insensitive
    must_not_include: list[str] = Field(default_factory=list)  # regex, case-insensitive
    min_length: int | None = None
    max_length: int | None = None

    @field_validator("must_include", "must_not_include")
    @classmethod
    def _valid_regex(cls, patterns: list[str]) -> list[str]:
        for pattern in patterns:
            re.compile(pattern)
        return patterns


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    input: str = Field(min_length=1)
    tags: list[str] = Field(min_length=1)
    split: Literal["train", "holdout"]
    reference_answer: str | None = None
    expect: Expectations = Field(default_factory=Expectations)
    judge: bool = True  # run LLM-judge checks (rubric + groundedness) when answered
    notes: str | None = None

    @field_validator("tags")
    @classmethod
    def _known_tags(cls, tags: list[str]) -> list[str]:
        unknown = set(tags) - KNOWN_TAGS
        if unknown:
            raise ValueError(f"unknown tags {sorted(unknown)}; known: {sorted(KNOWN_TAGS)}")
        return tags


def load_cases(cases_dir: Path) -> list[EvalCase]:
    """Load every ``*.yaml`` file in ``cases_dir`` (each a list of cases), sorted by file."""
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for path in sorted(cases_dir.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
        if not isinstance(raw, list):
            raise ValueError(f"{path}: expected a list of cases")
        for item in raw:
            case = EvalCase.model_validate(item)
            if case.id in seen:
                raise ValueError(f"{path}: duplicate case id {case.id!r}")
            seen.add(case.id)
            cases.append(case)
    return cases


def select_cases(
    cases: list[EvalCase],
    tags: list[str] | None = None,
    split: str = "all",
    ids: list[str] | None = None,
) -> list[EvalCase]:
    selected = cases
    if tags:
        wanted = set(tags)
        selected = [c for c in selected if wanted & set(c.tags)]
    if split != "all":
        selected = [c for c in selected if c.split == split]
    if ids:
        wanted_ids = set(ids)
        selected = [c for c in selected if c.id in wanted_ids]
    return selected
