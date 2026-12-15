"""JUnit XML: one <testcase> per (case, trial) so CI systems can show eval results natively."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from llm_eval.runner import RunResult


def render_junit(run: RunResult) -> str:
    trials = run.trials
    failures = sum(1 for t in trials if t.status == "scored" and not t.passed)
    errors = sum(1 for t in trials if t.status == "error")
    skipped = sum(1 for t in trials if t.status == "truncated")
    suite = ET.Element(
        "testsuite",
        {
            "name": f"llm-eval.{run.meta.prompt_version}.{run.meta.mode}",
            "tests": str(len(trials)),
            "failures": str(failures),
            "errors": str(errors),
            "skipped": str(skipped),
            "timestamp": run.meta.created_at,
        },
    )
    props = ET.SubElement(suite, "properties")
    for key in ("mode", "mode_label", "simulated", "app_model", "judge_model", "prompt_version"):
        ET.SubElement(props, "property", {"name": key, "value": str(getattr(run.meta, key))})
    for t in trials:
        name = t.case_id if run.meta.trials == 1 else f"{t.case_id}[trial{t.trial}]"
        case = ET.SubElement(
            suite,
            "testcase",
            {
                "classname": f"evals.{t.tags[0]}",
                "name": name,
                "time": f"{t.latency_s:.4f}",
            },
        )
        if t.status == "error":
            ET.SubElement(case, "error", {"message": t.error or "error"})
        elif t.status == "truncated":
            ET.SubElement(case, "skipped", {"message": "response truncated at max_tokens"})
        elif not t.passed:
            failing = [c for c in t.checks if c.status == "fail"]
            el = ET.SubElement(
                case,
                "failure",
                {
                    "message": ", ".join(c.name for c in failing),
                },
            )
            el.text = "\n".join(f"{c.name} ({c.category}): {c.message}" for c in failing)
        answer = (t.answer or {}).get("answer") or t.raw_text or ""
        ET.SubElement(case, "system-out").text = f"input: {t.input}\nanswer: {answer}"
    ET.indent(suite)
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(suite, encoding="unicode")
