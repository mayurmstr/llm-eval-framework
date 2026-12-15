# Architecture

The repository holds two things that ship together: the **feature under test** (`app/`) and the **eval framework** (`llm_eval/`) that measures it. The boundary between them is one small interface, `ModelClient`.

## Layout

```text
app/                          the LLM feature (a support assistant for fictional "Cloudnote")
  knowledge_base/*.md         15 help-center docs with id/title front matter (one is poisoned)
  prompts/v1.md, v2.md        prompt versions; editing one is a "release"
  kb.py                       loads the knowledge base
  retriever.py                BM25 in pure Python; deterministic tie-breaking
  schema.py                   AssistantAnswer (Pydantic) + the JSON schema sent to the API
  llm.py                      ModelRequest/ModelResponse/ModelClient + AnthropicClient (live)
  assistant.py                SupportAssistant.answer(): retrieve -> call model -> validate

llm_eval/                     the eval framework
  cases.py                    EvalCase model, YAML loading, selection by tag/split/id
  config.py                   evals/config.yaml (+ CLAUDE_MODEL / JUDGE_MODEL env overrides)
  providers/
    __init__.py               mode resolution and client factory (live/record/replay/mock/auto)
    cassette.py               CassetteStore, RecordingClient, ReplayClient
    mock.py                   MockClient: rule-based assistant + heuristic judge (NOT Claude)
  judge.py                    LLM judge: rubric and claim-level groundedness, strict JSON
  checks/                     one function per check: (CheckContext) -> CheckResult
    deterministic.py safety.py grounding.py judge_rubric.py budget.py
  runner.py                   evaluate_case() and run_eval(); TrialRecord / RunResult
  aggregate.py                pass rates, Wilson intervals, pass@k, perf, gate
  compare.py                  per-case diff of two runs
  calibrate.py                judge vs human agreement (Cohen's kappa, per-criterion MAE)
  reporting/                  self-contained HTML and JUnit XML
  cli.py                      run | compare | calibrate | report

evals/
  cases/*.yaml                49 cases across smoke, grounding, regression, safety, out_of_scope
  calibration/*.yaml          16 human-labelled answers for judge calibration
  config.yaml                 models, effort, thresholds, budgets, pricing
  mock_expectations.yaml      seeded mock failures, pinned as strict xfails in pytest
  cassettes/                  recordings (empty until you run `make record`)

tests/                        unit tests + tests/test_evals.py (one pytest test per case)
```

## Data flow for one case

```mermaid
sequenceDiagram
    participant R as Runner
    participant A as SupportAssistant
    participant B as BM25Retriever
    participant C as ModelClient
    participant K as Checks
    participant J as Judge
    R->>A: answer(case.input, trial)
    A->>B: search(question, top_k=3, min_score=1.0)
    B-->>A: ranked documents
    A->>C: ModelRequest(purpose="answer", system=prompt file, user=docs + question)
    C-->>A: ModelResponse(text, stop_reason, usage, served_model, source)
    A-->>R: AssistantResult(status, parsed answer, retrieved ids, request, response)
    R->>K: run every check with CheckContext
    K->>J: rubric() and groundedness() when an answer exists
    J->>C: ModelRequest(purpose="judge_rubric" / "judge_grounding")
    K-->>R: CheckResult list (pass | fail | skip | error)
    R-->>R: TrialRecord(status scored | truncated | error, passed, cost, judge cost)
```

Key decisions:

- **The eval calls the real entry point.** The runner never rebuilds the Claude request. Retrieval, prompt assembly, schema validation and refusal handling are the production code paths.
- **One client interface for every mode.** `live`, `record`, `replay` and `mock` all implement `ModelClient.complete(ModelRequest) -> ModelResponse`. The judge goes through the same interface, so judge calls are recorded and replayed too.
- **Outcomes vs failures.** `AssistantResult.status` is `ok`, `invalid_output` (scored as a schema failure), `refused_by_api` (scored; satisfies must-decline cases) or `truncated` (counted, excluded from pass rates). Provider errors and judge errors make the trial `status: error`: counted, excluded from pass rates, and failing the gate through `max_errors`. Missing credentials abort the run.
- **Served-model assertion.** A live response whose `model` differs from the request without a recorded fallback marks the trial as an error rather than scoring it.
- **Determinism.** Retrieval breaks ties by document id, case files load in sorted order, the mock is a pure function of the request (plus the trial number for its one seeded flaky case), and `ThreadPoolExecutor.map` keeps result order stable.

## Cassettes

`cassette_key()` hashes purpose, model, prompt version, trial, the full system prompt, the full user turn, the output schema, effort and max_tokens. Editing a prompt or a knowledge-base document therefore invalidates the affected recordings and replay fails loudly, instead of serving stale answers. Each cassette stores `recorded_from` (`anthropic` or `mock`); replay surfaces it in the run's mode label and keeps mock-derived runs flagged as simulated.

## Extension points

- **Another model or provider:** implement `ModelClient` and add it to `llm_eval/providers/__init__.py`.
- **A new check:** add a function to a module under `llm_eval/checks/` and to that module's `CHECKS` list. See [writing-evals.md](writing-evals.md#adding-a-check).
- **Another feature under test:** replace `SupportAssistant` in `runner.run_eval` with your entry point. The checks only need `AssistantResult`-shaped output.
- **Model A vs model B:** `CLAUDE_MODEL=claude-sonnet-5-5 llm-eval run --mode live` then compare the saved `runs/*.json`, or extend `compare` to take models instead of prompt versions.
