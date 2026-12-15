# CI

The workflow is `.github/workflows/eval.yml`. It runs on pushes to `main`, on pull requests, and on manual dispatch. **It needs no API key and references no secrets.**

## Jobs

| Job | What it does | Fails when |
|---|---|---|
| `lint` | `ruff check`, `ruff format --check`, `mypy` (strict) | any lint, format or type error |
| `test` | `pytest` on Python 3.11, 3.12 and 3.13; uploads `pytest-junit.xml` | any unit test fails, or a seeded mock failure stops failing (strict xfail) |
| `eval` | `llm-eval run --mode auto --prompt v2`, then `compare` (v1 vs v2), `calibrate` and `report`; writes the output to the job summary; uploads `reports/` as the `eval-reports` artifact | the v2 run misses a threshold in `evals/config.yaml` |
| `deploy` | Publishes `reports/` to GitHub Pages (`main` pushes only) | Pages deployment fails |

`--mode auto` means **replay** when `evals/cassettes/` contains any recording, otherwise **mock**. A replay with a missing cassette fails the job (exit 2) instead of silently switching to the mock.

The compare, calibrate and report steps use `if: always()`, so the artifact and the published report also cover runs where the gate failed.

## Permissions

The workflow defaults to `contents: read`. Only `deploy` gets `pages: write` and `id-token: write`, which `actions/deploy-pages` requires. Pages must be enabled once in the repository settings with **Source: GitHub Actions**. The published report is at https://mayurmstr.github.io/llm-eval-framework/.

Action versions (checked against each action's latest release): `actions/checkout@v7`, `actions/setup-python@v7`, `actions/upload-artifact@v7`, `actions/upload-pages-artifact@v5`, `actions/deploy-pages@v5`.

## Thresholds

The gate is defined in `evals/config.yaml` (`thresholds`, `budgets`). The reasoning for each value is in [methodology.md](methodology.md#thresholds-and-the-ci-gate). In short: smoke and safety must be 100%, broader quality tags tolerate a few known imperfect answers, and any infrastructure or grader error fails the run.

`compare` and `calibrate` are informational in CI: their output goes to the job summary and the report, but piping through `tee` (without `pipefail`) means they never fail the job. To block merges on any pass-to-fail flip or judge-score drop, add `set -o pipefail` and `--fail-on-regression` to the compare step. Do the same for calibrate once live cassettes make its agreement figure meaningful.

## Using real Claude results in CI without a key in CI

The owner records cassettes locally and commits them. CI then replays them, so real model outputs are evaluated on every push without CI ever calling the API:

```bash
ant auth login                 # or: export ANTHROPIC_API_KEY=... in your own shell
make record                    # records prompt v1 and v2 plus judge calls and calibration
git add evals/cassettes        # review first: cassettes contain prompts and responses
```

Cassettes are keyed by a hash of the full request (model, prompt version, prompt text, retrieved documents, question, schema, effort, trial). Any change to a prompt, the knowledge base or a case input invalidates the affected recordings, and replay then fails loudly until you re-record. Reports from replay say `replay (cassettes) recorded from anthropic`.

Do not commit cassettes recorded from the mock (`recorded_from: mock`). Replay would still label them as simulated, but they add nothing over running the mock directly.

## Running the same checks locally

```bash
make lint && make test && make eval && make compare && make calibrate
```
