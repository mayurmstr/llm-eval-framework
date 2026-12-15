from __future__ import annotations

import xml.etree.ElementTree as ET

from llm_eval.aggregate import finalize
from llm_eval.checks.base import CheckResult
from llm_eval.compare import compare_runs
from llm_eval.reporting import render_html, render_junit
from llm_eval.runner import RunResult
from tests.test_aggregate_and_gate import _meta, trial


def _judge(score: float, ok: bool = True) -> list[CheckResult]:
    return [
        CheckResult(
            name="judge_rubric", category="judge", status="pass" if ok else "fail", score=score
        )
    ]


def _run(config, prompt: str, rows: list[tuple[str, bool, float]], simulated: bool = True):
    trials = [trial(cid, ok, ["smoke"], checks=_judge(score, ok)) for cid, ok, score in rows]
    return finalize(
        RunResult(
            meta=_meta(
                prompt_version=prompt,
                simulated=simulated,
                mode_label="mock" if simulated else "live (Claude API)",
            ),
            trials=trials,
        ),
        config,
    )


def test_compare_classifies_fixes_regressions_and_score_drops(config):
    base = _run(
        config, "v1", [("a", False, 0.2), ("b", True, 0.9), ("c", True, 0.9), ("d", True, 0.8)]
    )
    cand = _run(
        config, "v2", [("a", True, 0.9), ("b", False, 0.3), ("c", True, 0.5), ("d", True, 0.75)]
    )
    result = compare_runs(base, cand, score_drop_threshold=0.15)
    status = {r["case_id"]: r["status"] for r in result["rows"]}
    assert status == {"a": "fixed", "b": "regressed", "c": "score_drop", "d": "unchanged_pass"}
    assert result["regressions"] == ["b", "c"]
    assert result["fixes"] == ["a"]
    overall = result["tag_table"][0]
    assert overall["tag"] == "(overall)"
    assert overall["delta"] == 0.0


def test_compare_reports_added_and_removed_cases(config):
    result = compare_runs(
        _run(config, "v1", [("old", True, 1.0)]), _run(config, "v2", [("new", True, 1.0)]), 0.15
    )
    assert {r["case_id"]: r["status"] for r in result["rows"]} == {"new": "added", "old": "removed"}


def test_html_labels_simulated_results_and_shows_sections(config):
    run = _run(config, "v2", [("a", True, 1.0), ("b", False, 0.2)])
    cmp = compare_runs(_run(config, "v1", [("a", False, 0.1), ("b", True, 0.9)]), run, 0.15)
    html = render_html(run, config.thresholds.tags, cmp)
    assert "SIMULATED RESULTS" in html
    assert "not Claude output" in html
    for section in (
        "CI gate",
        "Score cards",
        "By check type",
        "By tag",
        "Failing cases",
        "Comparison: prompt v1",
        "Cost and latency",
        "All cases",
    ):
        assert section in html
    assert "<script" not in html
    assert "http://" not in html


def test_html_for_real_runs_has_no_simulated_banner(config):
    html = render_html(
        _run(config, "v2", [("a", True, 1.0)], simulated=False), config.thresholds.tags
    )
    assert "SIMULATED" not in html
    assert "Responses from the Claude API" in html


def test_html_escapes_model_output(config):
    run = _run(config, "v2", [("a", False, 0.1)])
    run.trials[0].answer = {"answer": "<script>alert(1)</script>", "citations": []}
    assert "<script>alert(1)" not in render_html(run, {})


def test_junit_counts_and_properties(config):
    run = _run(config, "v2", [("a", True, 1.0), ("b", False, 0.2)])
    root = ET.fromstring(render_junit(run))
    assert root.attrib["tests"] == "2"
    assert root.attrib["failures"] == "1"
    props = {p.attrib["name"]: p.attrib["value"] for p in root.iter("property")}
    assert props["simulated"] == "True"
    assert props["mode"] == "mock"
    failure = root.find("testcase[@name='b']/failure")
    assert failure is not None
    assert "judge_rubric" in failure.attrib["message"]
