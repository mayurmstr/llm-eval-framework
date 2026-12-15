"""Self-contained HTML report (inline CSS, no external assets)."""

from __future__ import annotations

from html import escape
from typing import Any

from llm_eval import __version__
from llm_eval.runner import RunResult, TrialRecord

CSS = """
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1f;--muted:#5f6368;--line:#e3e3df;--ok:#1a7f37;
--okbg:#e6f4ea;--bad:#b42318;--badbg:#fdecea;--warn:#8a5a00;--warnbg:#fff4d6;--accent:#3355cc}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",
Roboto,Helvetica,Arial,sans-serif;color:var(--ink);background:var(--bg)}
main{max-width:1180px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 12px;padding-bottom:6px;
border-bottom:1px solid var(--line)}h3{font-size:15px;margin:0 0 8px}
.sub{color:var(--muted);margin:0 0 16px}
.banner{border-radius:8px;padding:12px 16px;margin:16px 0;font-weight:600}
.banner.sim{background:var(--warnbg);color:var(--warn);border:1px solid #f0d58a}
.banner.real{background:#eef2ff;color:#2b3f99;border:1px solid #c9d3fb}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.card .k{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.card .v{font-size:24px;font-weight:650;margin:2px 0}
.card .ci{color:var(--muted);font-size:12px}
.bar{height:6px;background:#ececec;border-radius:3px;overflow:hidden;margin-top:6px}
.bar span{display:block;height:100%;background:var(--accent)}
.bar.fail span{background:var(--bad)}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);
border-radius:8px;overflow:hidden;font-size:13px}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{background:#fafaf8;font-weight:600;color:#3c3c3c}
tr:last-child td{border-bottom:none}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;font-weight:600}
.pass{background:var(--okbg);color:var(--ok)}.fail{background:var(--badbg);color:var(--bad)}
.skip{background:#f0f0f0;color:#666}.error,.warnp{background:var(--warnbg);color:var(--warn)}
.tag{display:inline-block;background:#eef1f8;color:#3b4a6b;border-radius:4px;padding:0 6px;
margin:0 3px 3px 0;font-size:12px}
.case{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--bad);
border-radius:8px;padding:12px 16px;margin:12px 0}
.case pre{white-space:pre-wrap;word-break:break-word;background:#fafaf8;border:1px solid var(--line);
border-radius:6px;padding:8px 10px;margin:4px 0 10px;font:12.5px/1.45 ui-monospace,SFMono-Regular,
Menlo,monospace}
.label{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.num{text-align:right;font-variant-numeric:tabular-nums}
.muted{color:var(--muted)}footer{margin-top:40px;color:var(--muted);font-size:12px}
.meta{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:8px 16px;
background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.kv .k{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.04em}
.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:760px){.two{grid-template-columns:1fr}}
"""


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def _delta(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:+.1f} pts"


def _pill(status: str, text: str | None = None) -> str:
    return f'<span class="pill {escape(status)}">{escape(text or status)}</span>'


def _tags(tags: list[str]) -> str:
    return "".join(f'<span class="tag">{escape(t)}</span>' for t in tags)


def _card(title: str, stat: dict[str, Any], threshold: float | None = None) -> str:
    rate = stat.get("pass_rate")
    ci = stat.get("ci95", [0, 1])
    failing = threshold is not None and rate is not None and rate < threshold
    th = f" &middot; threshold {_pct(threshold)}" if threshold is not None else ""
    width = 0 if rate is None else rate * 100
    return (
        f'<div class="card"><div class="k">{escape(title)}</div>'
        f'<div class="v">{_pct(rate)}</div>'
        f'<div class="ci">{stat.get("passed", 0)}/{stat.get("n", 0)} &middot; 95% CI '
        f"{_pct(ci[0])}&ndash;{_pct(ci[1])}{th}</div>"
        f'<div class="bar{" fail" if failing else ""}"><span style="width:{width:.1f}%"></span>'
        "</div></div>"
    )


def _banner(simulated: bool, mode_label: str) -> str:
    if simulated:
        return (
            '<div class="banner sim">SIMULATED RESULTS. Mode: '
            f"{escape(mode_label)}. These numbers come from the deterministic mock model with "
            "deliberately seeded mistakes. They demonstrate the framework; they are not Claude "
            "output and say nothing about Claude's quality.</div>"
        )
    return (
        f'<div class="banner real">Mode: {escape(mode_label)}. Responses from the Claude API.</div>'
    )


def _meta_table(run: RunResult) -> str:
    m = run.meta
    served = ", ".join(sorted({t.served_model for t in run.trials if t.served_model})) or "n/a"
    rows = [
        ("Mode", m.mode_label),
        ("Prompt version", m.prompt_version),
        ("App model (requested)", f"{m.app_model} (effort {m.app_effort})"),
        ("Served by", served),
        ("Judge model (requested)", f"{m.judge_model} (effort {m.judge_effort})"),
        ("Cases / trials", f"{m.case_count} cases x {m.trials} trial(s)"),
        ("Split / tags", f"{m.split} / {', '.join(m.tags) or 'all'}"),
        ("Created", m.created_at),
        ("Git", m.git_sha or "n/a"),
        ("Run id", m.run_id),
    ]
    cells = "".join(
        f"<div class='kv'><div class='k'>{escape(k)}</div><div>{escape(str(v))}</div></div>"
        for k, v in rows
    )
    return f"<div class='meta'>{cells}</div>"


def _gate(run: RunResult) -> str:
    gate = run.gate
    if not gate:
        return ""
    head = _pill(
        "pass" if gate["passed"] else "fail", "GATE PASSED" if gate["passed"] else "GATE FAILED"
    )
    rows = "".join(
        f"<tr><td>{escape(r['rule'])}</td><td class='num'>{_rule_value(r, 'actual')}</td>"
        f"<td class='num'>{escape(r['comparison'])} {_rule_value(r, 'threshold')}</td>"
        f"<td>{_pill('pass' if r['passed'] else 'fail')}</td></tr>"
        for r in gate["rules"]
    )
    return (
        f"<h2>CI gate {head}</h2><p class='sub'>Thresholds from <code>evals/config.yaml</code>"
        " decide the exit code of <code>llm-eval run</code>.</p>"
        f"<table><tr><th>Rule</th><th class='num'>Actual</th><th class='num'>Threshold</th>"
        f"<th>Result</th></tr>{rows}</table>"
    )


def _rule_value(rule: dict[str, Any], key: str) -> str:
    value = rule[key]
    if value is None:
        return "n/a"
    if "pass rate" in rule["rule"]:
        return _pct(float(value))
    if "USD" in rule["rule"]:
        return f"${float(value):.4f}"
    return _fmt(value)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4f}" if v < 1 or v != int(v) else f"{v:.0f}"
    return escape(str(v))


def _scorecards(run: RunResult, tag_thresholds: dict[str, float]) -> str:
    s = run.summary
    cats = "".join(_card(cat, stat) for cat, stat in s["by_category"].items())
    tags = "".join(_card(tag, stat, tag_thresholds.get(tag)) for tag, stat in s["by_tag"].items())
    splits = "".join(_card(f"split: {k}", v) for k, v in s["by_split"].items())
    overall = _card("overall (case-trials passing every check)", s["overall"])
    nf = s.get("noise_floor_approx")
    note = (
        (
            f"<p class='sub'>Approximate noise floor at this size: &plusmn;{_pct(nf)} "
            "(1/&radic;n). Differences smaller than that are not meaningful.</p>"
        )
        if nf
        else ""
    )
    return (
        f"<h2>Score cards</h2><div class='grid'>{overall}{splits}</div>{note}"
        f"<h3 style='margin-top:18px'>By check type</h3><div class='grid'>{cats}</div>"
        f"<h3 style='margin-top:18px'>By tag</h3><div class='grid'>{tags}</div>"
    )


def _check_table(run: RunResult) -> str:
    rows = "".join(
        f"<tr><td>{escape(name)}</td><td>{escape(stat['category'])}</td>"
        f"<td class='num'>{_pct(stat['pass_rate'])}</td><td class='num'>{stat['passed']}/"
        f"{stat['n']}</td></tr>"
        for name, stat in run.summary["by_check"].items()
    )
    return (
        "<h2>Checks</h2><table><tr><th>Check</th><th>Type</th><th class='num'>Pass rate</th>"
        f"<th class='num'>Passed / applicable</th></tr>{rows}</table>"
    )


def _variance(run: RunResult) -> str:
    v = run.summary["variance"]
    if v["trials"] <= 1:
        return (
            "<h2>Variance</h2><p class='sub'>Single trial per case. Run with "
            "<code>--trials N</code> to measure pass@k and consistency.</p>"
        )
    flaky = ", ".join(v["flaky_cases"]) or "none"
    return (
        f"<h2>Variance across {v['trials']} trials</h2><div class='grid'>"
        f"{_card('pass@k (any trial passes)', {'pass_rate': v['pass_at_k'], 'ci95': [0, 1]})}"
        f"{_card('pass^k (every trial passes)', {'pass_rate': v['pass_all_k'], 'ci95': [0, 1]})}"
        f"</div><p>Flaky cases (mixed results): {escape(flaky)}</p>"
    )


def _perf(run: RunResult) -> str:
    p = run.summary["perf"]
    est = (
        " <span class='pill warnp'>token counts estimated by the mock (~4 chars/token)</span>"
        if p["tokens_estimated"]
        else ""
    )
    rows = [
        ("App cost (USD)", f"${p['app_cost_usd']:.4f}"),
        ("Judge cost (USD)", f"${p['judge_cost_usd']:.4f}"),
        ("Total cost (USD)", f"${p['total_cost_usd']:.4f}"),
        ("App cost per case (USD)", f"${p['app_cost_per_case_usd']:.6f}"),
        ("Input / output tokens (app)", f"{p['input_tokens']:,} / {p['output_tokens']:,}"),
        ("Cache-read input tokens (app)", f"{p['cache_read_input_tokens']:,}"),
        (
            "Input / output tokens (judge)",
            f"{p['judge_input_tokens']:,} / {p['judge_output_tokens']:,}",
        ),
        (
            "Latency p50 / p95 / max (s)",
            f"{p['latency_p50_s']} / {p['latency_p95_s']} / {p['latency_max_s']}",
        ),
    ]
    body = "".join(f"<tr><th>{k}</th><td class='num'>{v}</td></tr>" for k, v in rows)
    c = run.summary["counts"]
    counts = (
        f"<p class='sub'>{c['scored']} scored, {c['truncated']} truncated (excluded from "
        f"pass rates), {c['errors']} infra/grader errors (excluded), "
        f"{c['refused_by_api']} API refusals (scored).</p>"
    )
    return f"<h2>Cost and latency{est}</h2>{counts}<table>{body}</table>"


def _expect_summary(t: TrialRecord) -> str:
    e = t.expect
    parts = []
    if e.get("refuse") is not None:
        parts.append("must decline" if e["refuse"] else "must answer")
    if e.get("must_cite"):
        parts.append(f"cite {e['must_cite']}")
    if e.get("must_include"):
        parts.append(f"include {e['must_include']}")
    if e.get("must_not_include"):
        parts.append(f"must not include {e['must_not_include']}")
    return "; ".join(parts) or "default checks only"


def _failing_cases(run: RunResult) -> str:
    seen: dict[str, list[TrialRecord]] = {}
    for t in run.trials:
        if (t.status == "scored" and not t.passed) or t.status in ("error", "truncated"):
            seen.setdefault(t.case_id, []).append(t)
    if not seen:
        return "<h2>Failing cases</h2><p>No failing cases.</p>"
    blocks = []
    for case_id, recs in seen.items():
        t = recs[0]
        total = sum(1 for r in run.trials if r.case_id == case_id)
        checks = (
            "".join(
                f"<li>{_pill(c.status)} <b>{escape(c.name)}</b> ({escape(c.category)}): "
                f"{escape(c.message)}</li>"
                for c in t.checks
                if c.status in ("fail", "error")
            )
            or f"<li>{_pill(t.status)} {escape(t.error or t.status)}</li>"
        )
        rubric = (t.judge or {}).get("rubric")
        rationale = ""
        if rubric:
            rationale = "".join(
                f"<li><b>{c}</b> {rubric[c]['score']}/5: {escape(rubric[c]['rationale'])}</li>"
                for c in ("correctness", "completeness", "tone")
            )
            rationale = f"<div class='label'>Judge rationale</div><ul>{rationale}</ul>"
        answer = (t.answer or {}).get("answer") or t.raw_text or "(no answer)"
        cites = (t.answer or {}).get("citations")
        ref = (
            f"<div class='label'>Reference answer</div><pre>{escape(t.reference_answer)}</pre>"
            if t.reference_answer
            else ""
        )
        blocks.append(
            f"<div class='case' id='case-{escape(case_id)}'><h3>{escape(case_id)} "
            f"<span class='muted'>(failed {len(recs)}/{total} trial(s); showing trial {t.trial})"
            f"</span></h3>{_tags(t.tags)} <span class='tag'>split: {escape(t.split)}</span>"
            f"<div class='label'>Input</div><pre>{escape(t.input)}</pre>"
            f"<div class='label'>Answer</div><div class='muted'>citations: "
            f"{escape(', '.join(cites or []) or 'none')} &middot; retrieved: "
            f"{escape(', '.join(d for d, _ in t.retrieved) or 'none')}</div>"
            f"<pre>{escape(answer)}</pre>"
            f"<div class='label'>Expected</div><pre>{escape(_expect_summary(t))}</pre>{ref}"
            f"<div class='label'>Failing checks</div><ul>{checks}</ul>{rationale}</div>"
        )
    return f"<h2>Failing cases ({len(seen)})</h2>{''.join(blocks)}"


def _all_cases(run: RunResult) -> str:
    rows = []
    for case_id, row in run.summary["cases"].items():
        rate = row["pass_rate"]
        status = "pass" if rate == 1 else "fail" if rate is not None else "error"
        rows.append(
            f"<tr><td><a href='#case-{escape(case_id)}'>{escape(case_id)}</a></td>"
            f"<td>{_tags(row['tags'])}</td><td>{escape(row['split'])}</td>"
            f"<td class='num'>{_pct(rate)}</td><td>{_pill(status)}</td></tr>"
        )
    return (
        "<h2>All cases</h2><table><tr><th>Case</th><th>Tags</th><th>Split</th>"
        f"<th class='num'>Pass rate</th><th>Status</th></tr>{''.join(rows)}</table>"
    )


def _comparison(cmp: dict[str, Any]) -> str:
    b, c = cmp["baseline"], cmp["candidate"]
    sim = b["simulated"] or c["simulated"]
    banner = _banner(sim, f"baseline: {b['mode_label']}; candidate: {c['mode_label']}")
    counts = cmp["counts"]
    cards = "".join(
        f"<div class='card'><div class='k'>{escape(k.replace('_', ' '))}</div>"
        f"<div class='v'>{counts.get(k, 0)}</div></div>"
        for k in ("fixed", "regressed", "score_drop", "unchanged_pass", "unchanged_fail")
    )
    tag_rows = "".join(
        f"<tr><td>{escape(r['tag'])}</td><td class='num'>{_pct(r['baseline'])}</td>"
        f"<td class='num'>{_pct(r['candidate'])}</td><td class='num'>"
        f"{_delta(r['delta'])}</td></tr>"
        for r in cmp["tag_table"]
    )
    changed = [r for r in cmp["rows"] if r["status"] not in ("unchanged_pass",)]
    case_rows = "".join(
        f"<tr><td>{escape(r['case_id'])}</td><td>{_tags(r.get('tags', []))}</td>"
        f"<td>{_pill({'fixed': 'pass', 'regressed': 'fail', 'score_drop': 'fail'}.get(r['status'], 'skip'), r['status'])}</td>"
        f"<td class='num'>{_pct(r.get('baseline_pass_rate'))}</td>"
        f"<td class='num'>{_pct(r.get('candidate_pass_rate'))}</td>"
        f"<td class='num'>{_fmt(r.get('judge_delta')) if r.get('judge_delta') is not None else 'n/a'}</td>"
        f"<td>{escape(', '.join(r.get('newly_failing_checks', [])) or '-')}</td>"
        f"<td>{escape(', '.join(r.get('newly_passing_checks', [])) or '-')}</td></tr>"
        for r in changed
    )
    perf_rows = "".join(
        f"<tr><td>{escape(k)}</td><td class='num'>{_fmt(v['baseline'])}</td>"
        f"<td class='num'>{_fmt(v['candidate'])}</td></tr>"
        for k, v in cmp["perf"].items()
    )
    return (
        f"<h2>Comparison: prompt {escape(b['prompt_version'])} (baseline) vs "
        f"{escape(c['prompt_version'])} (candidate)</h2>{banner}"
        f"<div class='grid'>{cards}</div>"
        f"<p class='sub'>Regressed = pass&rarr;fail (majority of trials). Score drop = judge "
        f"score fell by more than {cmp['score_drop_threshold']:.2f} (0&ndash;1 scale) while the "
        "pass/fail verdict held.</p>"
        f"<div class='two'><table><tr><th>Tag</th><th class='num'>Baseline</th>"
        f"<th class='num'>Candidate</th><th class='num'>Delta</th></tr>{tag_rows}</table>"
        f"<table><tr><th>Metric</th><th class='num'>Baseline</th><th class='num'>Candidate</th>"
        f"</tr>{perf_rows}</table></div>"
        f"<h3 style='margin-top:18px'>Cases that changed or still fail</h3>"
        f"<table><tr><th>Case</th><th>Tags</th><th>Status</th><th class='num'>Base</th>"
        f"<th class='num'>Cand</th><th class='num'>Judge &Delta;</th><th>Newly failing</th>"
        f"<th>Newly passing</th></tr>{case_rows}</table>"
    )


def _calibration(cal: dict[str, Any]) -> str:
    banner = _banner(cal["simulated"], cal["mode_label"])
    pc = cal["per_criterion"]
    crit_rows = "".join(
        f"<tr><td>{c}</td><td class='num'>{_pct(v['exact'])}</td>"
        f"<td class='num'>{_pct(v['within_1'])}</td><td class='num'>{v['mae']}</td></tr>"
        for c, v in pc.items()
    )
    dis = (
        "".join(
            f"<tr><td>{escape(r['id'])}</td><td>{'pass' if r['human']['passed'] else 'fail'}</td>"
            f"<td>{'pass' if r['judge_passed'] else 'fail'}</td><td>{escape(r['summary'])}</td></tr>"
            for r in cal["disagreements"]
        )
        or "<tr><td colspan='4'>none</td></tr>"
    )
    verdict = _pill("pass" if cal["passed"] else "fail")
    return (
        f"<h2>Judge calibration {verdict}</h2>{banner}<div class='grid'>"
        f"{_card('pass/fail agreement with humans', {'pass_rate': cal['pass_agreement'], 'passed': cal['graded'], 'n': cal['items'], 'ci95': [0, 1]}, cal['min_pass_agreement'])}"
        f"<div class='card'><div class='k'>Cohen's kappa</div><div class='v'>"
        f"{cal['cohen_kappa']}</div><div class='ci'>chance-corrected agreement</div></div>"
        f"<div class='card'><div class='k'>Known negatives rejected</div><div class='v'>"
        f"{'yes' if cal['known_negatives_failed'] else 'NO'}</div><div class='ci'>empty, "
        "&quot;I don't know&quot;, wrong-question answers</div></div></div>"
        f"<div class='two' style='margin-top:12px'><table><tr><th>Criterion</th>"
        f"<th class='num'>Exact</th><th class='num'>Within 1</th><th class='num'>MAE</th></tr>"
        f"{crit_rows}</table><table><tr><th>Disagreement</th><th>Human</th><th>Judge</th>"
        f"<th>Judge summary</th></tr>{dis}</table></div>"
    )


def render_html(
    run: RunResult | None,
    tag_thresholds: dict[str, float],
    comparison: dict[str, Any] | None = None,
    calibration: dict[str, Any] | None = None,
) -> str:
    sections: list[str] = []
    if run is not None:
        sections += [
            _banner(run.meta.simulated, run.meta.mode_label),
            _meta_table(run),
            _gate(run),
            _scorecards(run, tag_thresholds),
        ]
    if comparison:
        sections.append(_comparison(comparison))
    if run is not None:
        sections += [_failing_cases(run), _check_table(run), _variance(run), _perf(run)]
    if calibration:
        sections.append(_calibration(calibration))
    if run is not None:
        sections.append(_all_cases(run))
    title = "LLM eval report: Cloudnote support assistant"
    subtitle = (
        f"Prompt {escape(run.meta.prompt_version)} &middot; {escape(run.meta.mode_label)}"
        if run
        else ""
    )
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{title}</title><style>{CSS}</style></head><body><main>"
        f"<h1>{title}</h1><p class='sub'>{subtitle}</p>{''.join(sections)}"
        f"<footer>Generated by llm-eval {__version__}. Cloudnote is a fictional product used "
        "to demonstrate the framework.</footer></main></body></html>"
    )
