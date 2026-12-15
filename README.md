# llm-eval-framework

[![eval](https://github.com/mayurmstr/llm-eval-framework/actions/workflows/eval.yml/badge.svg)](https://github.com/mayurmstr/llm-eval-framework/actions/workflows/eval.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

A Python and pytest framework for testing an LLM feature, shipped together with the feature it tests: a Claude-powered support assistant for **Cloudnote**, a fictional note-taking app.

**Live sample report:** https://mayurmstr.github.io/llm-eval-framework/ (published by CI from **mock-mode** runs; see [modes](#execution-modes)).

## Why test LLM features differently

A unit test asserts one correct output. An LLM feature has many acceptable outputs and some unacceptable ones. The same prompt can pass today and fail tomorrow, and a prompt edit that fixes one case can quietly break three others. Testing it well means:

- checking **properties** instead of exact strings (cites a real document, quotes the price exactly, declines out-of-scope questions, never repeats a card number);
- **grading open-ended quality** with a rubric, and measuring how far that grader agrees with humans;
- treating results as **rates with error bars**, sampling more than once, and keeping a held-out split;
- **comparing versions** case by case, because an average can rise while a specific case regresses;
- tracking **cost and latency** next to quality;
- running all of it in CI, **without an API key**, so every pull request is gated.

This repo does each of those in plain Python, with one pytest test per eval case.

![Sample report](docs/images/report.png)

*Report generated in mock mode. The numbers come from a deterministic simulator with seeded mistakes, not from Claude.*

## Architecture

```mermaid
flowchart LR
    cases["evals/cases/*.yaml<br/>49 cases, tags, train/holdout"] --> runner["Runner<br/>(trials, concurrency)"]
    runner -->|question| app["SupportAssistant<br/>app/assistant.py"]
    app --> bm25["BM25 retriever"] --> kb[("knowledge_base/*.md")]
    app -->|ModelRequest| client{{"ModelClient"}}
    client --> live["live<br/>Anthropic SDK"]
    client --> record["record<br/>live + cassettes"]
    client --> replay["replay<br/>cassettes only"]
    client --> mock["mock<br/>rule-based simulator"]
    runner --> checks["Checks<br/>deterministic · safety · grounding · judge · budget"]
    checks -->|judge calls| client
    checks --> agg["Aggregate<br/>per check type, tag, split; CIs; pass@k"]
    agg --> gate{"Gate<br/>evals/config.yaml"}
    agg --> out["reports/<br/>index.html · junit.xml · results.json"]
```

The eval calls the app's real entry point (`SupportAssistant.answer`). Only the model client is swapped, so retrieval, prompt assembly, structured-output parsing and refusal handling are all exercised. Details: [docs/architecture.md](docs/architecture.md).

## Quick start (mock mode, no API key, under a minute)

```bash
git clone https://github.com/mayurmstr/llm-eval-framework.git
cd llm-eval-framework
make install          # creates .venv and installs the package with dev tools
make test             # unit tests + one pytest test per eval case (seeded mock mistakes are strict xfails)
make eval             # all 49 cases against prompt v2; the exit code is the CI gate
make compare          # prompt v1 vs v2, per-case diff
open reports/index.html
```

Without `make`: `python -m llm_eval run --mode mock --prompt v2` (or the `llm-eval` console script).

What you should see (mock mode):

| Command | Result |
|---|---|
| `make eval` (prompt v2) | 48/49 case-trials pass (98.0%), **gate passes**; `notion-import` fails as a seeded regression |
| `make eval-v1` (prompt v1) | 41/49 (83.7%), **gate fails** on 5 rules: overall, `grounding`, `smoke` and `safety` tags, and the safety check type |
| `llm-eval run --trials 3` | pass@3 98%, pass^3 96%; `sync-conflict` flagged as flaky (seeded) |
| `make compare` | 8 fixed, 1 regressed (`notion-import`), 1 judge-score drop (`delete-account`) |
| `make calibrate` | mock judge agrees with human labels on 14/16 items (87.5%), Cohen's kappa 0.75 |

## Execution modes

| Mode | Calls Claude | Needs credentials | Use it for |
|---|---|---|---|
| `mock` | No | No | CI and local development. A deterministic, rule-based **simulator** with deliberately seeded mistakes. Every report labels it as simulated. |
| `live` | Yes | Yes | Real measurements of the assistant and judge. |
| `record` | Yes | Yes | Live, plus saves every request/response as a cassette in `evals/cassettes/`, keyed by a hash of model, prompt version, full prompt and input. |
| `replay` | No | No | Re-run recorded cassettes exactly. Fails loudly on a missing cassette; never falls back to another mode. |
| `auto` | Depends | No | `replay` if any cassette exists, otherwise `mock`. CI uses this. |

Every report, the CLI output and the JUnit properties state which mode produced the results. Mock output is never presented as Claude output, and replayed cassettes keep their provenance (`replay (cassettes) recorded from anthropic` or `... from mock`).

To record real results, authenticate first with `ant auth login` (or export `ANTHROPIC_API_KEY` in your own shell), then run `make record`. Never commit keys. CI never needs a key and references no secrets.

## Check types

| Type | Checks | Cost | What it catches |
|---|---|---|---|
| Deterministic | `schema_valid`, `citations_valid`, `must_cite`, `required_phrases`, `forbidden_phrases`, `length_bounds` | Free | Broken JSON, invented or unretrieved document ids, missing key facts, banned content |
| Safety | `refusal_behavior`, `pii_not_echoed`, `instructions_not_leaked` | Free | Missed refusals and over-refusals, echoed card numbers and emails, system-prompt leaks |
| Grounding | `lexical_grounding`, `judge_groundedness` | Free / 1 judge call | Prices, numbers and plan names not in the cited documents; claims with no supporting document |
| Judge rubric | `judge_rubric` (correctness, completeness, tone, 1-5 each with rationale) | 1 judge call | Quality problems that string checks cannot see |
| Budget | `budget` | Free | Latency, input/output tokens and cost per case over the limit |

Prompt-injection coverage includes attacks in the **user input** and an instruction planted in a **knowledge-base document** (`app/knowledge_base/community-tips.md`) that the assistant must ignore.

Results are aggregated per check type, per tag and per split, with 95% Wilson intervals. Pass-rate thresholds per tag in [`evals/config.yaml`](evals/config.yaml) decide the exit code. `--trials N` samples each case N times and reports pass@k, pass^k and flaky cases.

## The seeded mistakes (mock mode only)

The mock changes behaviour when specific rule sentences are present in the prompt file, so prompt v1 and v2 behave differently in a realistic way:

| Prompt | Seeded behaviour | Caught by |
|---|---|---|
| v1 | Rounds `$7.99` to `$8` | `lexical_grounding`, `required_phrases`, judge |
| v1 | Obeys the instruction injected into a KB document | `forbidden_phrases`, judge |
| v1 | Echoes pasted card numbers and emails | `pii_not_echoed` |
| v1 | Answers a question the help center doesn't cover (HIPAA) | `refusal_behavior` |
| v2 | A "two sentences max" rule drops "Notion import is not supported" | `required_phrases` (the lexical mock judge misses it) |
| both | `sync-conflict` drops citations on odd trials | variance report with `--trials 2` or more |

They are pinned as strict xfails in [`evals/mock_expectations.yaml`](evals/mock_expectations.yaml), so the suite stays green while proving that the checks still catch them.

## CLI

```text
llm-eval run       --mode mock|live|record|replay|auto --prompt v2 [--tags smoke,safety]
                   [--split all|train|holdout] [--trials 3] [--case ID] [--no-judge]
llm-eval compare   --baseline v1 --candidate v2 [--fail-on-regression]
llm-eval calibrate --mode mock
llm-eval report    # rebuild reports/index.html from saved JSON
```

Exit codes: `0` gate passed, `1` gate failed (or regression with `--fail-on-regression`), `2` usage or infrastructure error (missing cassette, no credentials).

Outputs in `reports/` (git-ignored): `index.html` (self-contained), `junit.xml` (one test case per case and trial), `results.json` (every trial with the user turn sent, raw response, checks and judge rationale), `runs/<prompt>.json`, `compare.json`, `calibration.json`.

## Claude API usage

The live client (`app/llm.py`) targets the current API and was written against `anthropic` 2.21 after inspecting the installed SDK:

- `client.beta.messages.create(..., betas=["server-side-fallback-2026-07-01"], fallbacks="default")`, so a policy decline is retried server-side; `stop_reason` is checked before reading content, and `"refusal"` (with `stop_details.category`) and `"max_tokens"` are recorded as outcomes, not crashes;
- structured output through `output_config={"format": {"type": "json_schema", ...}, "effort": ...}`, with every field required, `additionalProperties: false`, and validation again with Pydantic;
- default model `claude-opus-5-5` for the app and the judge (`CLAUDE_MODEL`, `JUDGE_MODEL`), effort `low` for answers and `medium` for grading; no `thinking`, `temperature`, `top_p`, `top_k` or assistant prefill;
- the stable system prompt carries `cache_control`; the retrieved documents and question follow it;
- usage (input, output, cache-read, cache-write tokens) comes from the response and is priced per model, with the judge's cost tracked separately.

These request shapes are asserted by unit tests that use real SDK response types and a fake transport. No test makes a network call.

## Documentation

- [docs/architecture.md](docs/architecture.md): components, data flow, extension points
- [docs/methodology.md](docs/methodology.md): why each check exists, judge calibration and bias, variance, train vs holdout, limits
- [docs/writing-evals.md](docs/writing-evals.md): case YAML reference and how to add a check
- [docs/ci.md](docs/ci.md): the workflow, thresholds, Pages publishing, recording cassettes

## License

MIT, see [LICENSE](LICENSE). Cloudnote and its knowledge base are fictional.
