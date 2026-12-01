# agent-pipeline

A production-style **multi-agent pipeline built with LangGraph**: a planner splits a task, writer agents run **in parallel**, an editor merges their work, a **panel of parallel judges** grades the draft, and a gate either approves it, sends it back for revision, or escalates to a human. Failure handling is part of the design: retries, timeouts, a circuit breaker, graceful degradation, and failure records kept in the graph state.

```mermaid
graph TD
  START([start]) --> plan
  plan -- Send x N --> worker
  plan -. planner failed .-> finalize
  worker --> synthesize
  synthesize -- Send x 3 --> judge
  synthesize -. too many failed sections .-> finalize
  judge --> gate
  gate -- score < threshold --> revise
  revise -- Send x 3 --> judge
  gate -- approved / budget exhausted / no quorum --> finalize
  finalize --> END([end])
```

## Agents

| Node | Role | Parallel? | Output |
|---|---|---|---|
| `plan` | Breaks the task into 3-5 independent subtasks (JSON-schema output, high effort) | – | `plan` |
| `worker` | Writes one section per subtask | yes, `Send` fan-out | `sections[]` (reducer: append) |
| `synthesize` | Editor merges sections, adds a summary, flags gaps | – | `draft` |
| `judge` | One judge per criterion: accuracy, completeness, clarity (low effort, schema output) | yes, `Send` fan-out | `verdicts[]` tagged by round |
| `gate` | Approve if every criterion ≥ threshold, otherwise revise, otherwise escalate | – | `status` |
| `revise` | Applies only the failing judges' feedback | – | new `draft`, `revision += 1` |

## Failure handling

Every LLM call goes through `resilience.call_with_retry`, which **never raises**. It returns an outcome object, so a failure becomes data in the graph state instead of an exception that kills the run.

| Failure | What happens |
|---|---|
| 429 / 529 / 5xx / connection drop | Retried with exponential backoff and jitter (`is_retryable` classifies Anthropic SDK errors) |
| Hung call | Per-attempt timeout → `StepTimeout` → retried |
| Refusal / bad request / invalid JSON | **Not** retried, because retrying can't fix it |
| Dependency down | Circuit breaker opens after N consecutive failures and fails fast during the cooldown |
| One writer fails permanently | Section marked `MISSING`, editor adds a *Known gaps* note, judges see the gap, run escalates to `needs_human_review` |
| More than 1/3 of the writers fail | Run aborts with `status=failed` before spending tokens on judging |
| Editor fails | Falls back to plain concatenation of the sections |
| A judge fails | Tolerated if a quorum (2 of 3) responded, otherwise escalates |
| Never converges | `max_revisions` budget, then `needs_human_review` |

Each run writes its full state (plan, sections, verdicts per round, failures, timestamped event trace) to `runs/*.json`.

## Demo (offline, no API key)

`FakeLLM` is a deterministic stand-in with configurable latency and **failure injection**, so the parallelism, retries and degraded paths all run in CI.

```bash
pip install -e ".[dev]"
agent-pipeline run "Design a rate limiter for a public API" --break-section risks --flaky 0.2
```

```
== trace ==
  + 0.00s  plan       planned 3 subtasks
  + 0.20s  worker     'Context' done in 0.2s (attempts=1)
  + 0.21s  worker     'Recommended approach' done in 0.2s (attempts=1)
  + 1.72s  worker     'Risks and mitigations' FAILED after 3 attempts
  + 1.92s  synthesize draft assembled
  + 2.12s  judge      accuracy: 9/10 (round 0)
  + 2.12s  judge      completeness: 5/10 (round 0)
  + 2.12s  judge      clarity: 9/10 (round 0)
  + 2.12s  gate       revise: completeness=5
  ...
== status: needs_human_review (still below threshold after 2 revisions) ==
```

The three workers start together and the three judges finish in the same instant, which shows the `Send` fan-out running in parallel.

With Claude:

```bash
export ANTHROPIC_API_KEY=...
agent-pipeline run "Write a migration plan from REST polling to webhooks" --llm claude
agent-pipeline graph      # print the compiled graph as Mermaid
```

`ClaudeLLM` uses `claude-opus-5-5` by default (override with `AGENT_PIPELINE_MODEL`). It sets a reasoning `effort` per role (high for planning, low for judging), uses structured outputs for the planner and judges, and turns on server-side refusal fallbacks. SDK-level retries are disabled so that `resilience.py` is the only retry layer.

## Tests

`pytest -q` runs 13 tests covering the happy path with one revision, a wall-clock check that the fan-out is parallel, transient-error recovery, a permanently broken section, the abort threshold, planner, editor and judge outages, refusals not being retried, timeouts, the circuit breaker, and the approval threshold.

## Layout

```
src/agent_pipeline/
  graph.py       LangGraph state, nodes, Send fan-outs, routing
  resilience.py  retry/backoff/jitter, timeout, circuit breaker
  prompts.py     system prompts, JSON schemas, judge rubrics
  llm.py         Claude client + retryable-error classification
  fake.py        offline LLM with latency + failure injection
  cli.py         `agent-pipeline run | graph`
```
