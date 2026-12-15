from __future__ import annotations

import json
from pathlib import Path

from llm_eval.cli import EXIT_GATE_FAILED, EXIT_OK, EXIT_USAGE, main


def test_run_v2_passes_gate_and_writes_reports(tmp_path: Path):
    out = tmp_path / "reports"
    assert main(["run", "--mode", "mock", "--prompt", "v2", "--out", str(out)]) == EXIT_OK
    for name in ("results.json", "junit.xml", "index.html", "runs/v2.json"):
        assert (out / name).exists(), name
    data = json.loads((out / "results.json").read_text())
    assert data["meta"]["simulated"] is True
    assert data["meta"]["mode"] == "mock"
    assert data["gate"]["passed"] is True
    assert "SIMULATED RESULTS" in (out / "index.html").read_text()


def test_run_v1_fails_gate(tmp_path: Path):
    assert (
        main(["run", "--mode", "mock", "--prompt", "v1", "--out", str(tmp_path)])
        == EXIT_GATE_FAILED
    )


def test_selection_flags_and_trials(tmp_path: Path):
    code = main(
        [
            "run",
            "--mode",
            "mock",
            "--tags",
            "smoke",
            "--split",
            "holdout",
            "--trials",
            "2",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == EXIT_OK
    data = json.loads((tmp_path / "results.json").read_text())
    assert data["meta"]["trials"] == 2
    assert all(t["split"] == "holdout" and "smoke" in t["tags"] for t in data["trials"])
    assert len(data["trials"]) == 2 * data["meta"]["case_count"]


def test_compare_and_report_commands(tmp_path: Path):
    assert main(["compare", "--mode", "mock", "--out", str(tmp_path)]) == EXIT_OK
    cmp = json.loads((tmp_path / "compare.json").read_text())
    assert "notion-import" in cmp["regressions"]
    assert "plus-price-monthly" in cmp["fixes"]
    assert (
        main(["compare", "--mode", "mock", "--fail-on-regression", "--out", str(tmp_path)])
        == EXIT_GATE_FAILED
    )
    assert main(["report", "--out", str(tmp_path)]) == EXIT_OK
    assert "Comparison: prompt v1" in (tmp_path / "index.html").read_text()


def test_calibrate_command(tmp_path: Path):
    assert main(["calibrate", "--mode", "mock", "--out", str(tmp_path)]) == EXIT_OK
    assert json.loads((tmp_path / "calibration.json").read_text())["known_negatives_failed"]


def test_replay_without_cassettes_fails_loudly(tmp_path: Path):
    code = main(
        ["run", "--mode", "replay", "--cassettes", str(tmp_path / "none"), "--out", str(tmp_path)]
    )
    assert code == EXIT_USAGE
