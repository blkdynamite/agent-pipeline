import time

import pytest

from agent_pipeline.fake import FakeLLM
from agent_pipeline.graph import PipelineConfig, run_pipeline
from agent_pipeline.llm import LLMRefusal
from agent_pipeline.resilience import CircuitBreaker, RetryConfig, call_with_retry

TASK = "Design a rate limiter for a public API"
FAST = RetryConfig(attempts=3, base_delay=0.001, timeout=5)


def cfg(**kw):
    return PipelineConfig(retry=FAST, breaker=CircuitBreaker(threshold=100), **kw)


def test_happy_path_revises_once_then_approves():
    llm = FakeLLM(latency=0)
    state = run_pipeline(TASK, llm, cfg())
    assert state["status"] == "approved"
    assert state["revision"] == 1
    assert {v["criterion"] for v in state["verdicts"]} == {"accuracy", "completeness", "clarity"}
    assert "## Next steps" in state["draft"]
    assert llm.calls.count("worker") == 3 and llm.calls.count("judge") == 6


def test_workers_and_judges_run_in_parallel():
    latency = 0.3
    t0 = time.perf_counter()
    run_pipeline(TASK, FakeLLM(latency=latency), cfg(max_revisions=0))
    elapsed = time.perf_counter() - t0
    # sequential would be plan + 3 workers + synth + 3 judges = 8 * latency
    assert elapsed < 5 * latency, elapsed


def test_transient_failures_are_retried():
    state = run_pipeline(TASK, FakeLLM(latency=0, transient_fail_rate=0.3, seed=3), cfg())
    assert state["status"] in {"approved", "needs_human_review"}
    assert len(state["sections"]) == 3


def test_permanently_broken_section_is_flagged_not_hidden():
    state = run_pipeline(TASK, FakeLLM(latency=0, broken_sections=("risks",)), cfg())
    assert [f["subtask"] for f in state["failures"]] == ["risks"]
    assert state["failures"][0]["attempts"] == 3
    assert "MISSING" in state["draft"] or "Known gaps" in state["draft"]
    assert state["status"] == "needs_human_review"  # judges keep failing completeness


def test_too_many_failures_aborts():
    state = run_pipeline(TASK, FakeLLM(latency=0, broken_sections=("risks", "context")), cfg())
    assert state["status"] == "failed"
    assert not state.get("verdicts")  # judges never ran


def test_planner_failure_ends_cleanly():
    state = run_pipeline(TASK, FakeLLM(latency=0, broken_roles=("planner",)), cfg())
    assert state["status"] == "failed" and state["failures"][0]["stage"] == "plan"


def test_editor_failure_falls_back_to_concatenation():
    state = run_pipeline(TASK, FakeLLM(latency=0, broken_roles=("synth",)), cfg())
    assert any(f["stage"] == "synthesize" for f in state["failures"])
    assert state["draft"].startswith(f"# {TASK}")
    assert state["status"] == "approved"


def test_judge_quorum():
    state = run_pipeline(TASK, FakeLLM(latency=0, broken_roles=("judge",)), cfg())
    assert state["status"] == "needs_human_review"
    assert state["reason"] == "judge quorum not met"


def test_refusal_is_not_retried():
    calls = []

    def refuse():
        calls.append(1)
        raise LLMRefusal("declined")

    out = call_with_retry(refuse, FAST)
    assert not out.ok and len(calls) == 1


def test_timeout_is_enforced():
    out = call_with_retry(lambda: time.sleep(1), RetryConfig(attempts=1, timeout=0.05))
    assert not out.ok and "StepTimeout" in out.error


def test_circuit_breaker_fails_fast():
    breaker = CircuitBreaker(threshold=2, cooldown=60)

    def boom():
        raise RuntimeError("down")

    call_with_retry(boom, RetryConfig(attempts=2, base_delay=0), breaker)
    calls = []
    out = call_with_retry(lambda: calls.append(1), FAST, breaker)
    assert not out.ok and "circuit open" in out.error and not calls


@pytest.mark.parametrize("threshold,expected", [(6, "approved"), (10, "needs_human_review")])
def test_threshold_controls_outcome(threshold, expected):
    state = run_pipeline(TASK, FakeLLM(latency=0), cfg(pass_threshold=threshold))
    assert state["status"] == expected
