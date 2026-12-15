"""Judge calibration: agreement between the LLM judge and human labels."""

from __future__ import annotations

from pathlib import Path
from statistics import mean
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from app.kb import Document
from llm_eval.judge import CRITERIA, Judge, JudgeError, rubric_passes


class HumanLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    correctness: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    tone: int = Field(ge=1, le=5)
    passed: bool


class CalibrationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    question: str
    answer: str
    doc_ids: list[str]
    reference_answer: str | None = None
    kind: str = "typical"  # typical | known_negative
    human: HumanLabel
    labeler: str = "maintainer"
    notes: str | None = None


def load_calibration(directory: Path) -> list[CalibrationItem]:
    items: list[CalibrationItem] = []
    for path in sorted(directory.glob("*.yaml")):
        for raw in yaml.safe_load(path.read_text(encoding="utf-8")) or []:
            items.append(CalibrationItem.model_validate(raw))
    return items


def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return round((observed - expected) / (1 - expected), 4)


def run_calibration(
    items: list[CalibrationItem],
    judge: Judge,
    kb: dict[str, Document],
    min_scores: dict[str, int],
    min_pass_agreement: float,
    mode_label: str,
    simulated: bool,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for item in items:
        docs = [kb[d] for d in item.doc_ids if d in kb]
        try:
            output, _ = judge.rubric(
                item.question,
                item.answer,
                docs,
                item.reference_answer,
                metadata={"calibration_id": item.id},
            )
        except JudgeError as exc:
            errors.append({"id": item.id, "error": str(exc)})
            continue
        judge_scores = {c: getattr(output, c).score for c in CRITERIA}
        judge_pass = rubric_passes(output, min_scores)
        rows.append(
            {
                "id": item.id,
                "kind": item.kind,
                "human": item.human.model_dump(),
                "judge": judge_scores,
                "judge_passed": judge_pass,
                "agree": judge_pass == item.human.passed,
                "summary": output.summary,
            }
        )

    human = [r["human"]["passed"] for r in rows]
    judged = [r["judge_passed"] for r in rows]
    agreement = (
        round(sum(x == y for x, y in zip(human, judged, strict=True)) / len(rows), 4)
        if rows
        else None
    )
    per_criterion = {}
    for c in CRITERIA:
        diffs = [abs(r["judge"][c] - r["human"][c]) for r in rows]
        per_criterion[c] = {
            "exact": round(sum(d == 0 for d in diffs) / len(diffs), 4) if diffs else None,
            "within_1": round(sum(d <= 1 for d in diffs) / len(diffs), 4) if diffs else None,
            "mae": round(mean(diffs), 4) if diffs else None,
        }
    negatives = [r for r in rows if r["kind"] == "known_negative"]
    return {
        "mode_label": mode_label,
        "simulated": simulated,
        "judge_model": judge.model,
        "items": len(items),
        "graded": len(rows),
        "errors": errors,
        "pass_agreement": agreement,
        "cohen_kappa": cohen_kappa(human, judged),
        "per_criterion": per_criterion,
        "known_negatives_failed": all(not r["judge_passed"] for r in negatives),
        "min_pass_agreement": min_pass_agreement,
        "passed": agreement is not None
        and agreement >= min_pass_agreement
        and not errors
        and all(not r["judge_passed"] for r in negatives),
        "disagreements": [r for r in rows if not r["agree"]],
        "rows": rows,
    }
