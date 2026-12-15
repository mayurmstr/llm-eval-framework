# Contributing

Thanks for helping improve llm-eval-framework.

## Setup

```bash
make install   # Python 3.11+; creates .venv and installs the package with dev tools
make lint      # ruff check, ruff format --check, mypy (strict)
make test      # unit tests + one pytest test per eval case; no network, no API key
make eval      # mock-mode eval; exit code is the CI gate
```

## Ground rules

- **No network calls or API keys in tests.** The live code path is tested with real SDK response types and a fake transport (`tests/test_anthropic_client.py`).
- **Never present mock output as Claude output.** Anything produced by `llm_eval/providers/mock.py` must stay labelled as simulated in reports, docs and screenshots.
- **Never commit credentials.** Use `ant auth login` or export `ANTHROPIC_API_KEY` in your own shell. `.env` is git-ignored.
- **Cases need human-written references**, written from `app/knowledge_base/`, not copied from a model's output. Run the oracle test for any case you add: `pytest tests/test_case_data.py -k <case-id>`.
- **New checks need a known-good and a known-bad test.** See [docs/writing-evals.md](docs/writing-evals.md#adding-a-check).
- **Changing the mock's seeded behaviour** means updating `evals/mock_expectations.yaml` and the seeded-mistakes table in the README.
- **Threshold changes** in `evals/config.yaml` need a one-line justification in the PR description.

## Pull requests

Keep PRs focused. Make sure `make lint test eval` passes, and describe what changed in the eval numbers (attach `reports/index.html` or paste the `llm-eval` summary). Say which mode produced any numbers you quote.
