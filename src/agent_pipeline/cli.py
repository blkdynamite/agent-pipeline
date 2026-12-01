"""agent-pipeline run "Design a rate limiter for a public API" [--llm claude] [--fail ...]"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .fake import FakeLLM
from .graph import PipelineConfig, build_graph, run_pipeline
from .resilience import RetryConfig


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="agent-pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run the pipeline on a task")
    run.add_argument("task")
    run.add_argument("--llm", choices=["fake", "claude"], default="fake")
    run.add_argument("--max-revisions", type=int, default=2)
    run.add_argument("--threshold", type=int, default=8)
    run.add_argument("--flaky", type=float, default=0.0, help="fake LLM: transient failure rate (0-1)")
    run.add_argument("--break-section", action="append", default=[], help="fake LLM: section id that always fails")
    run.add_argument("--out", default="runs")

    sub.add_parser("graph", help="print the graph as Mermaid")

    args = p.parse_args(argv)
    if args.cmd == "graph":
        print(build_graph(FakeLLM(latency=0)).get_graph().draw_mermaid())
        return

    if args.llm == "claude":
        from .llm import ClaudeLLM

        llm = ClaudeLLM()
        retry = RetryConfig(attempts=3, base_delay=1.0, timeout=300)
    else:
        llm = FakeLLM(transient_fail_rate=args.flaky, broken_sections=tuple(args.break_section))
        retry = RetryConfig(attempts=3, base_delay=0.05, timeout=10)

    cfg = PipelineConfig(max_revisions=args.max_revisions, pass_threshold=args.threshold, retry=retry)
    t0 = time.perf_counter()
    state = run_pipeline(args.task, llm, cfg)
    elapsed = time.perf_counter() - t0

    print("== trace ==")
    start = state["events"][0]["t"] if state.get("events") else 0
    for e in state.get("events", []):
        print(f"  +{e['t'] - start:5.2f}s  {e['node']:<10} {e['msg']}")
    print(f"\n== status: {state.get('status')} ({state.get('reason', '')}) in {elapsed:.2f}s ==")
    if state.get("failures"):
        print("failures:")
        for f in state["failures"]:
            print("  ", f)
    print("\n== final brief ==\n")
    print(state.get("draft", "(none)"))

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    path = out / f"run-{int(time.time())}.json"
    path.write_text(json.dumps(state, indent=2, default=str))
    print(f"\nfull state saved to {path}")


if __name__ == "__main__":
    main()
