# Common tasks. `make install` once, then `make test` / `make eval` / `make compare`.
VENV   ?= .venv
PY     ?= $(VENV)/bin/python
EVAL   := $(PY) -m llm_eval
PROMPT ?= v2

.PHONY: help install test lint format eval eval-v1 compare calibrate record replay report screenshot clean

help:  ## Show targets
	@grep -E '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

install:  ## Create .venv and install the package with dev tools
	python3 -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"

test:  ## Unit tests + one pytest test per eval case (mock mode, no network)
	$(PY) -m pytest

lint:  ## Ruff lint, format check and mypy (strict)
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .
	$(PY) -m mypy

format:  ## Apply ruff formatting and safe fixes
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

eval:  ## Run all cases against prompt $(PROMPT) with the MOCK model; exit code = CI gate
	$(EVAL) run --mode mock --prompt $(PROMPT)

eval-v1:  ## Same for prompt v1 (expected to FAIL the gate: seeded mistakes)
	$(EVAL) run --mode mock --prompt v1

compare:  ## Diff prompt v1 vs v2 with the MOCK model
	$(EVAL) compare --mode mock --baseline v1 --candidate v2

calibrate:  ## Judge-vs-human agreement (MOCK judge)
	$(EVAL) calibrate --mode mock

record:  ## Call real Claude and save cassettes (needs `ant auth login` or ANTHROPIC_API_KEY)
	@echo "Recording with the Claude API. Credentials come from 'ant auth login' or ANTHROPIC_API_KEY."
	$(EVAL) run --mode record --prompt v1
	$(EVAL) run --mode record --prompt v2
	$(EVAL) compare --mode replay --baseline v1 --candidate v2
	$(EVAL) calibrate --mode record

replay:  ## Re-run from saved cassettes only (fails on any missing cassette)
	$(EVAL) run --mode replay --prompt $(PROMPT)

report:  ## Rebuild reports/index.html from saved JSON
	$(EVAL) report

screenshot:  ## Capture docs/images/report.png from reports/index.html (needs Node + Playwright)
	npx --yes playwright screenshot --viewport-size=1280,1600 \
		"file://$(CURDIR)/reports/index.html" docs/images/report.png

clean:  ## Remove generated reports and caches
	rm -rf reports .pytest_cache .mypy_cache .ruff_cache
	find . -name __pycache__ -type d -prune -not -path "./$(VENV)/*" -exec rm -rf {} +
