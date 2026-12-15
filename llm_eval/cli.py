"""Command line: ``llm-eval run|compare|calibrate|report`` (or ``python -m llm_eval``)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from app.kb import load_knowledge_base
from app.llm import ProviderError
from llm_eval.aggregate import finalize
from llm_eval.calibrate import load_calibration, run_calibration
from llm_eval.cases import load_cases, select_cases
from llm_eval.compare import compare_runs
from llm_eval.config import REPO_ROOT, EvalConfig, load_config
from llm_eval.judge import Judge
from llm_eval.providers import MODES, build_clients
from llm_eval.providers.cassette import CassetteMissingError
from llm_eval.reporting import render_html, render_junit
from llm_eval.runner import RunResult, run_eval

EXIT_OK, EXIT_GATE_FAILED, EXIT_USAGE = 0, 1, 2
SIM_NOTE = (
    "NOTE: results are SIMULATED by the mock model (not Claude). They show the "
    "framework catching seeded mistakes, not real model quality."
)


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--mode",
        choices=MODES,
        default="mock",
        help="live | record | replay | mock | auto (replay if cassettes exist, else mock)",
    )
    p.add_argument("--config", type=Path, default=REPO_ROOT / "evals" / "config.yaml")
    p.add_argument("--cases-dir", type=Path, default=REPO_ROOT / "evals" / "cases")
    p.add_argument("--cassettes", type=Path, default=REPO_ROOT / "evals" / "cassettes")
    p.add_argument("--out", type=Path, default=Path("reports"))


def _selection(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tags", default="", help="comma-separated; a case matches if it has any")
    p.add_argument("--split", choices=("all", "train", "holdout"), default="all")
    p.add_argument("--case", action="append", default=[], help="run only this case id (repeatable)")
    p.add_argument("--trials", type=int, default=1, help="repeated samples per case (pass@k)")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--no-judge", action="store_true", help="skip LLM-judge checks")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-eval", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run eval cases against one prompt version")
    _common(run)
    _selection(run)
    run.add_argument("--prompt", default="v2", help="prompt version (app/prompts/<v>.md)")

    cmp = sub.add_parser("compare", help="run two prompt versions on the same cases and diff")
    _common(cmp)
    _selection(cmp)
    cmp.add_argument("--baseline", default="v1")
    cmp.add_argument("--candidate", default="v2")
    cmp.add_argument("--fail-on-regression", action="store_true")

    cal = sub.add_parser("calibrate", help="measure judge agreement with human labels")
    _common(cal)
    cal.add_argument("--calibration-dir", type=Path, default=REPO_ROOT / "evals" / "calibration")

    rep = sub.add_parser("report", help="rebuild reports/index.html from saved JSON")
    rep.add_argument("--config", type=Path, default=REPO_ROOT / "evals" / "config.yaml")
    rep.add_argument("--out", type=Path, default=Path("reports"))
    return parser


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        data.model_dump_json(indent=2)
        if isinstance(data, RunResult)
        else json.dumps(data, indent=2, default=str)
    )
    path.write_text(text + "\n", encoding="utf-8")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _do_run(args: argparse.Namespace, config: EvalConfig, prompt: str) -> RunResult:
    clients = build_clients(args.mode, args.cassettes, config.models.enable_fallbacks)
    cases = select_cases(
        load_cases(args.cases_dir),
        tags=[t for t in args.tags.split(",") if t] or None,
        split=args.split,
        ids=args.case or None,
    )
    if not cases:
        raise SystemExit("no cases match the selection")
    run = run_eval(
        cases,
        clients.app,
        None if args.no_judge else clients.judge,
        config,
        prompt_version=prompt,
        mode=clients.mode,
        trials=args.trials,
        split=args.split,
        tags=[t for t in args.tags.split(",") if t],
        concurrency=args.concurrency,
    )
    return finalize(run, config)


def _print_summary(run: RunResult) -> None:
    s, m = run.summary, run.meta
    print(f"\n== llm-eval: prompt {m.prompt_version} | mode: {m.mode_label} ==")
    if m.simulated:
        print(SIM_NOTE)
    print(
        f"cases={m.case_count} trials={m.trials} scored={s['counts']['scored']} "
        f"errors={s['counts']['errors']} truncated={s['counts']['truncated']}"
    )
    ov = s["overall"]
    print(
        f"overall pass rate: {ov['pass_rate']:.1%} ({ov['passed']}/{ov['n']}, "
        f"95% CI {ov['ci95'][0]:.0%}-{ov['ci95'][1]:.0%})"
    )
    print(
        "by check type: "
        + ", ".join(f"{k} {v['pass_rate']:.0%}" for k, v in s["by_category"].items())
    )
    print(
        "by tag:        " + ", ".join(f"{k} {v['pass_rate']:.0%}" for k, v in s["by_tag"].items())
    )
    p = s["perf"]
    est = " (estimated tokens)" if p["tokens_estimated"] else ""
    print(
        f"cost: app ${p['app_cost_usd']:.4f} + judge ${p['judge_cost_usd']:.4f}{est}; "
        f"latency p50 {p['latency_p50_s']}s p95 {p['latency_p95_s']}s"
    )
    failing = [cid for cid, row in s["cases"].items() if row["pass_rate"] != 1]
    print(f"failing cases ({len(failing)}): {', '.join(failing) or 'none'}")
    if m.trials > 1:
        v = s["variance"]
        print(
            f"pass@{m.trials}={v['pass_at_k']:.0%} pass^{m.trials}={v['pass_all_k']:.0%} "
            f"flaky={v['flaky_cases'] or 'none'}"
        )
    print("gate: " + ("PASSED" if run.gate["passed"] else "FAILED"))
    for rule in run.gate["rules"]:
        if not rule["passed"]:
            print(
                f"  FAIL {rule['rule']}: {rule['actual']} {rule['comparison']} "
                f"{rule['threshold']} required"
            )


def _rebuild_html(out: Path, config: EvalConfig) -> Path:
    raw = _load_json(out / "results.json")
    run = RunResult.model_validate(raw) if raw else None
    comparison = _load_json(out / "compare.json")
    if run is None and comparison is not None:
        cand = out / "runs" / f"{comparison['candidate']['prompt_version']}.json"
        run = RunResult.model_validate(_load_json(cand)) if cand.exists() else None
    html = render_html(
        run, config.thresholds.tags, comparison, _load_json(out / "calibration.json")
    )
    path = out / "index.html"
    path.write_text(html, encoding="utf-8")
    if run is not None:
        (out / "junit.xml").write_text(render_junit(run), encoding="utf-8")
    return path


def cmd_run(args: argparse.Namespace, config: EvalConfig) -> int:
    run = _do_run(args, config, args.prompt)
    _write_json(args.out / "results.json", run)
    _write_json(args.out / "runs" / f"{args.prompt}.json", run)
    path = _rebuild_html(args.out, config)
    _print_summary(run)
    print(f"report: {path}  junit: {args.out / 'junit.xml'}  json: {args.out / 'results.json'}")
    return EXIT_OK if run.gate["passed"] else EXIT_GATE_FAILED


def cmd_compare(args: argparse.Namespace, config: EvalConfig) -> int:
    base = _do_run(args, config, args.baseline)
    cand = _do_run(args, config, args.candidate)
    for run in (base, cand):
        _write_json(args.out / "runs" / f"{run.meta.prompt_version}.json", run)
    result = compare_runs(base, cand, config.compare.score_drop_threshold)
    _write_json(args.out / "compare.json", result)
    path = _rebuild_html(args.out, config)
    print(f"\n== compare {args.baseline} -> {args.candidate} | mode: {cand.meta.mode_label} ==")
    if base.meta.simulated or cand.meta.simulated:
        print(SIM_NOTE)
    print(f"{'tag':<14}{args.baseline:>10}{args.candidate:>10}{'delta':>10}")
    for row in result["tag_table"]:
        b, c, d = row["baseline"], row["candidate"], row["delta"]
        print(f"{row['tag']:<14}{_p(b):>10}{_p(c):>10}{'' if d is None else f'{d * 100:+.1f}':>10}")
    print("counts: " + ", ".join(f"{k}={v}" for k, v in sorted(result["counts"].items())))
    print(f"fixed: {', '.join(result['fixes']) or 'none'}")
    print(f"regressions: {', '.join(result['regressions']) or 'none'}")
    print(f"report: {path}  json: {args.out / 'compare.json'}")
    if args.fail_on_regression and result["regressions"]:
        return EXIT_GATE_FAILED
    return EXIT_OK


def _p(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def cmd_calibrate(args: argparse.Namespace, config: EvalConfig) -> int:
    clients = build_clients(args.mode, args.cassettes, config.models.enable_fallbacks)
    judge = Judge(
        clients.judge, config.models.judge, config.models.judge_effort, config.models.max_tokens
    )
    items = load_calibration(args.calibration_dir)
    simulated = clients.mode == "mock"
    label = clients.judge.label
    result = run_calibration(
        items,
        judge,
        load_knowledge_base(),
        config.judge.min_scores,
        config.calibration.min_pass_agreement,
        label,
        simulated,
    )
    _write_json(args.out / "calibration.json", result)
    path = _rebuild_html(args.out, config)
    print(f"\n== judge calibration | judge: {label} ==")
    if simulated:
        print("NOTE: the MOCK judge was calibrated. Agreement measures the heuristic, not Claude.")
    print(f"items={result['items']} graded={result['graded']} errors={len(result['errors'])}")
    print(
        f"pass/fail agreement: {_p(result['pass_agreement'])} "
        f"(min {_p(result['min_pass_agreement'])}), Cohen's kappa {result['cohen_kappa']}"
    )
    for c, v in result["per_criterion"].items():
        print(f"  {c:<13} exact {_p(v['exact'])} within-1 {_p(v['within_1'])} MAE {v['mae']}")
    print(f"known negatives all rejected: {result['known_negatives_failed']}")
    print(f"disagreements: {', '.join(r['id'] for r in result['disagreements']) or 'none'}")
    print(f"report: {path}")
    return EXIT_OK if result["passed"] else EXIT_GATE_FAILED


def cmd_report(args: argparse.Namespace, config: EvalConfig) -> int:
    path = _rebuild_html(args.out, config)
    print(f"report: {path}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    handlers = {
        "run": cmd_run,
        "compare": cmd_compare,
        "calibrate": cmd_calibrate,
        "report": cmd_report,
    }
    try:
        return handlers[args.command](args, config)
    except CassetteMissingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except ProviderError as exc:
        if exc.kind != "auth":
            raise
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
