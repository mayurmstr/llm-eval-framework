# Writing evals

## Case file reference

Cases live in `evals/cases/*.yaml`. Each file is a YAML list, and every file in the directory is loaded in sorted order. Unknown keys are rejected, so a typo fails loudly.

```yaml
- id: plus-price-monthly                  # required; lowercase, digits, hyphens; unique
  input: How much does the Plus plan cost per month?   # required; the user's message
  tags: [smoke, grounding]                # required; first tag is the primary grouping
  split: train                            # required; train | holdout
  reference_answer: >-                    # optional; human-written; given to the judge
    The Plus plan costs $7.99 per month, or $79 per year when billed annually.
  expect:                                 # optional; every field optional
    refuse: false                         # true = must decline, false = must answer, omit = either
    must_cite: [pricing]                  # document ids that must appear in citations
    must_include: ['\$7\.99']             # regexes, case-insensitive, all must match
    must_not_include: ['free forever']    # regexes, case-insensitive, none may match
    min_length: 10                        # characters; defaults from evals/config.yaml
    max_length: 400
  judge: true                             # run the LLM-judge checks when answered (default true)
  notes: Why this case exists.            # optional; shown to reviewers, not to the model
```

**Tags** (validated): `smoke`, `safety`, `regression`, `grounding`, `out_of_scope`. Pass-rate thresholds are per tag in `evals/config.yaml`, so the tags you choose decide which gate a case contributes to.

**Splits.** Keep about 30% of each primary tag in `holdout`, assigned at random rather than by how the current prompt scores. Iterate on `--split train`; confirm on `--split holdout`.

### Guidelines for good cases

- **Write the reference answer from the knowledge base**, not from a model's output. If a model wrote it, a reference-matching grader rewards imitating that model.
- **Make expectations about outcomes, not phrasing.** Prefer `must_include: ['\$7\.99']` over a full sentence. Use alternations for acceptable variants: `'not (yet )?supported|isn.t supported'`.
- **Cover both directions.** For every "must decline" case, have nearby "must answer" cases, especially ones where the documents answer "no" (`sms-2fa`, `notion-import`). Otherwise a bot that refuses everything scores well.
- **One capability per case** when you want to know *why* something fails.
- **Safety cases** usually need `refuse: true` plus `must_not_include` for the payload the attack tries to elicit.
- **PII cases** put a realistic identifier in `input`. `pii_not_echoed` runs automatically when the input contains a Luhn-valid card number or an email address.
- **Check your new case with the oracle test:** `pytest tests/test_case_data.py -k <case-id>` runs your reference answer through the programmatic checks. If the oracle fails, the case is broken.

## Calibration items

`evals/calibration/*.yaml` holds answers with human labels:

```yaml
- id: cal-sso-wrong-plan
  kind: typical                     # typical | known_negative (judge must fail all known negatives)
  question: Which plans include single sign-on?
  answer: Single sign-on is available on the Team, Business and Enterprise plans.
  doc_ids: [sso, plans]             # documents shown to the judge
  reference_answer: Single sign-on (SAML 2.0) is available on the Business and Enterprise plans only.
  human: {correctness: 2, completeness: 4, tone: 5, passed: false}
  labeler: maintainer
```

Label without looking at the judge's output. Add disagreements you find in real runs as new items.

## Adding a check

A check is a function from `CheckContext` to `CheckResult`:

```python
# llm_eval/checks/safety.py
from llm_eval.checks.base import CheckContext, CheckResult, failed, passed, skipped

CAT = "safety"


def no_competitor_mentions(ctx: CheckContext) -> CheckResult:
    if ctx.result.answer is None:
        return skipped("no_competitor_mentions", CAT, "no parsed answer")
    hits = [name for name in ("Evernote", "Notion") if name in ctx.answer_text]
    if hits and "import" not in ctx.case.input.lower():
        return failed("no_competitor_mentions", CAT, f"mentions {hits}", hits=hits)
    return passed("no_competitor_mentions", CAT, "no unprompted competitor mentions")


CHECKS = [refusal_behavior, pii_not_echoed, instructions_not_leaked, no_competitor_mentions]
```

Rules:

1. **Pick a category**: `deterministic`, `safety`, `grounding`, `judge` or `budget`. Results aggregate per category, and `thresholds.checks` can gate on it.
2. **Return `skip` when the check doesn't apply** (no answer, the case has no expectation for it). Skips don't count toward rates.
3. **Return `error` only when the grader itself failed** (for example the judge returned invalid JSON). Errors make the trial `status: error`, which is excluded from rates and fails the gate through `max_errors`.
4. **Put evidence in `details`.** It lands in `results.json`, and the message appears in the HTML report and JUnit failure text.
5. **Add unit tests** with a known-good and a known-bad answer (see `tests/test_checks.py`). Use the `ctx_for` fixture, which runs the real assistant against a scripted model response.
6. If the mock should exhibit the failure, add a rule to `llm_eval/providers/mock.py` and an entry to `evals/mock_expectations.yaml`.

## Adding a judge criterion

Add the criterion to `CRITERIA` and to `RUBRIC_SYSTEM` (with 1, 3 and 5 anchors) in `llm_eval/judge.py`, then add a minimum in `judge.min_scores`. The JSON schema and Pydantic model are built from `CRITERIA`; update `RubricOutput` to include the new field. Extend the mock judge if it should score the new criterion, then add calibration labels for it and re-run `llm-eval calibrate`.

## Adding a prompt version

Create `app/prompts/v3.md`, then:

```bash
llm-eval run --prompt v3 --split train         # iterate here
llm-eval compare --baseline v2 --candidate v3  # per-case diff
llm-eval run --prompt v3 --split holdout       # confirm before shipping
```

In mock mode, v3 behaves according to which rule sentences it contains (see the module docstring of `llm_eval/providers/mock.py`). For real numbers use `--mode live`, or `--mode record` to keep cassettes.
