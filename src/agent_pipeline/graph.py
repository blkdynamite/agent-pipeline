"""The multi-agent pipeline as a LangGraph state machine.

    START -> plan -> (fan-out) worker x N -> synthesize -> (fan-out) judge x 3 -> gate
                                                 ^                                |
                                                 +------------ revise <-----------+  (score < threshold)
    gate -> finalize -> END   (approved | needs_human_review | failed)

* Workers and judges run in parallel via LangGraph's ``Send`` API.
* Every LLM call goes through ``call_with_retry`` (backoff, timeout, circuit breaker), and a
  call that still fails becomes a ``failures`` record in state instead of crashing the run.
* The pipeline degrades gracefully: missing sections are flagged, a failed editor falls back to
  concatenation, and a missing judge is tolerated as long as a quorum responds.
"""

from __future__ import annotations

import operator
import time
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from . import prompts
from .llm import LLM, complete_json
from .resilience import CircuitBreaker, RetryConfig, call_with_retry


class PipelineState(TypedDict, total=False):
    task: str
    plan: list[dict]
    sections: Annotated[list[dict], operator.add]
    failures: Annotated[list[dict], operator.add]
    draft: str
    verdicts: Annotated[list[dict], operator.add]
    revision: int
    status: str
    reason: str
    events: Annotated[list[dict], operator.add]


class WorkerInput(TypedDict):
    task: str
    subtask: dict


class JudgeInput(TypedDict):
    task: str
    draft: str
    criterion: str
    round: int


@dataclass
class PipelineConfig:
    max_revisions: int = 2
    pass_threshold: int = 8
    max_failed_fraction: float = 0.34  # abort if more than a third of the sections failed
    judge_quorum: int = 2
    max_subtasks: int = 6
    criteria: tuple[str, ...] = tuple(prompts.RUBRICS)
    retry: RetryConfig = field(default_factory=RetryConfig)
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)


def _event(node: str, msg: str, **extra: Any) -> dict:
    return {"t": round(time.time(), 3), "node": node, "msg": msg, **extra}


def build_graph(llm: LLM, cfg: PipelineConfig | None = None):
    cfg = cfg or PipelineConfig()

    def guarded(fn):
        return call_with_retry(fn, cfg.retry, cfg.breaker)

    # ---------------------------------------------------------------- plan
    def plan(state: PipelineState) -> dict:
        out = guarded(
            lambda: complete_json(
                llm, f"Task: {state['task']}", system=prompts.PLANNER_SYSTEM,
                schema=prompts.PLAN_SCHEMA, effort="high",
            )
        )
        if not out.ok:
            return {"status": "failed", "reason": "planner failed",
                    "failures": [{"stage": "plan", "error": out.error, "attempts": out.attempts}],
                    "events": [_event("plan", "planner failed", error=out.error)]}
        subtasks, seen = [], set()
        for st in out.value["subtasks"][: cfg.max_subtasks]:
            if st["id"] in seen:  # defend against duplicate ids from the model
                st = {**st, "id": f"{st['id']}-{len(seen)}"}
            seen.add(st["id"])
            subtasks.append(st)
        if not subtasks:
            return {"status": "failed", "reason": "planner returned no subtasks",
                    "events": [_event("plan", "empty plan")]}
        return {"plan": subtasks, "revision": 0, "status": "running",
                "events": [_event("plan", f"planned {len(subtasks)} subtasks",
                                  subtasks=[s["title"] for s in subtasks])]}

    def fan_out_workers(state: PipelineState):
        if state.get("status") == "failed":
            return "finalize"
        return [Send("worker", {"task": state["task"], "subtask": st}) for st in state["plan"]]

    # ---------------------------------------------------------------- workers (parallel)
    def worker(inp: WorkerInput) -> dict:
        st = inp["subtask"]
        prompt = (f"Overall task: {inp['task']}\n\nSection id: {st['id']}\n"
                  f"Section title: {st['title']}\nInstructions: {st['instructions']}")
        t0 = time.perf_counter()
        out = guarded(lambda: llm.complete(prompt, system=prompts.WORKER_SYSTEM, effort="medium"))
        took = round(time.perf_counter() - t0, 2)
        if not out.ok:
            return {"failures": [{"stage": "worker", "subtask": st["id"], "error": out.error,
                                  "attempts": out.attempts}],
                    "events": [_event("worker", f"'{st['title']}' FAILED after {out.attempts} attempts",
                                      error=out.error)]}
        return {"sections": [{"id": st["id"], "title": st["title"], "content": out.value,
                              "attempts": out.attempts}],
                "events": [_event("worker", f"'{st['title']}' done in {took}s (attempts={out.attempts})")]}

    # ---------------------------------------------------------------- synthesize
    def synthesize(state: PipelineState) -> dict:
        by_id = {s["id"]: s for s in state.get("sections", [])}
        missing = [st for st in state["plan"] if st["id"] not in by_id]
        if len(missing) / len(state["plan"]) > cfg.max_failed_fraction:
            return {"status": "failed",
                    "reason": f"{len(missing)}/{len(state['plan'])} sections failed",
                    "events": [_event("synthesize", "too many failed sections, aborting")]}
        parts = [by_id[st["id"]]["content"] if st["id"] in by_id
                 else f"## {st['title']}\n\nMISSING: this section could not be generated."
                 for st in state["plan"]]
        body = "\n\n".join(parts)
        out = guarded(lambda: llm.complete(f"Task: {state['task']}\n\nSections:\n\n{body}",
                                           system=prompts.SYNTH_SYSTEM, effort="medium"))
        if out.ok:
            return {"draft": out.value, "events": [_event("synthesize", "draft assembled",
                                                          missing=[m["id"] for m in missing])]}
        # Degrade instead of dying: plain concatenation is worse but still reviewable.
        return {"draft": f"# {state['task']}\n\n{body}",
                "failures": [{"stage": "synthesize", "error": out.error, "attempts": out.attempts}],
                "events": [_event("synthesize", "editor failed; fell back to concatenation")]}

    def fan_out_judges(state: PipelineState):
        if state.get("status") == "failed":
            return "finalize"
        rnd = state.get("revision", 0)
        return [Send("judge", {"task": state["task"], "draft": state["draft"], "criterion": c, "round": rnd})
                for c in cfg.criteria]

    # ---------------------------------------------------------------- judges (parallel)
    def judge(inp: JudgeInput) -> dict:
        c = inp["criterion"]
        prompt = (f"Task given to the writers: {inp['task']}\n\nCriterion: {c}\n"
                  f"Rubric: {prompts.RUBRICS[c]}\n\n<brief>\n{inp['draft']}\n</brief>")
        out = guarded(lambda: complete_json(llm, prompt, system=prompts.JUDGE_SYSTEM,
                                            schema=prompts.JUDGE_SCHEMA, effort="low"))
        if not out.ok:
            return {"verdicts": [{"criterion": c, "round": inp["round"], "score": None,
                                  "feedback": "", "error": out.error}],
                    "failures": [{"stage": "judge", "criterion": c, "error": out.error}],
                    "events": [_event("judge", f"{c} judge failed", error=out.error)]}
        score = max(1, min(10, int(out.value["score"])))  # clamp model output
        return {"verdicts": [{"criterion": c, "round": inp["round"], "score": score,
                              "feedback": out.value["feedback"]}],
                "events": [_event("judge", f"{c}: {score}/10 (round {inp['round']})")]}

    # ---------------------------------------------------------------- gate
    def gate(state: PipelineState) -> dict:
        rnd = state.get("revision", 0)
        current = [v for v in state["verdicts"] if v["round"] == rnd and v["score"] is not None]
        if len(current) < cfg.judge_quorum:
            return {"status": "needs_human_review", "reason": "judge quorum not met",
                    "events": [_event("gate", "quorum not met")]}
        low = [v for v in current if v["score"] < cfg.pass_threshold]
        if not low:
            return {"status": "approved", "reason": "all judges passed",
                    "events": [_event("gate", "approved")]}
        if rnd >= cfg.max_revisions:
            return {"status": "needs_human_review",
                    "reason": f"still below threshold after {rnd} revisions",
                    "events": [_event("gate", "revision budget exhausted")]}
        return {"status": "revise",
                "events": [_event("gate", "revise: " + ", ".join(f"{v['criterion']}={v['score']}" for v in low))]}

    def route_after_gate(state: PipelineState) -> str:
        return "revise" if state["status"] == "revise" else "finalize"

    # ---------------------------------------------------------------- revise
    def revise(state: PipelineState) -> dict:
        rnd = state.get("revision", 0)
        feedback = "\n".join(f"- [{v['criterion']} {v['score']}/10] {v['feedback']}"
                             for v in state["verdicts"]
                             if v["round"] == rnd and v["score"] is not None and v["score"] < cfg.pass_threshold)
        out = guarded(lambda: llm.complete(
            f"Task: {state['task']}\n\nJudge feedback:\n{feedback}\n\n<brief>\n{state['draft']}\n</brief>",
            system=prompts.REVISE_SYSTEM, effort="medium"))
        if not out.ok:
            return {"status": "failed", "reason": "reviser failed",
                    "failures": [{"stage": "revise", "error": out.error}],
                    "events": [_event("revise", "reviser failed")]}
        return {"draft": out.value, "revision": rnd + 1, "status": "running",
                "events": [_event("revise", f"revision {rnd + 1} written")]}

    def finalize(state: PipelineState) -> dict:
        return {"events": [_event("finalize", f"status={state.get('status')}")]}

    g = StateGraph(PipelineState)
    g.add_node("plan", plan)
    g.add_node("worker", worker)
    g.add_node("synthesize", synthesize)
    g.add_node("judge", judge)
    g.add_node("gate", gate)
    g.add_node("revise", revise)
    g.add_node("finalize", finalize)

    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", fan_out_workers, ["worker", "finalize"])
    g.add_edge("worker", "synthesize")  # waits for every parallel worker branch
    g.add_conditional_edges("synthesize", fan_out_judges, ["judge", "finalize"])
    g.add_edge("judge", "gate")
    g.add_conditional_edges("gate", route_after_gate, ["revise", "finalize"])
    g.add_conditional_edges("revise", fan_out_judges, ["judge", "finalize"])
    g.add_edge("finalize", END)
    return g.compile()


def run_pipeline(task: str, llm: LLM, cfg: PipelineConfig | None = None) -> PipelineState:
    graph = build_graph(llm, cfg)
    return graph.invoke({"task": task}, {"recursion_limit": 50})
