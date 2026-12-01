"""Deterministic offline LLM with latency and failure injection.

Lets the whole graph (parallelism, retries, revise loop, degraded paths) run in CI and in demos
without an API key. It routes on the system prompt to know which agent role is calling.
"""

from __future__ import annotations

import json
import random
import re
import threading
import time

from . import prompts


class InjectedTransientError(RuntimeError):
    """Stands in for a 529 overloaded / dropped connection."""


_ROLE = {
    prompts.PLANNER_SYSTEM: "planner",
    prompts.WORKER_SYSTEM: "worker",
    prompts.SYNTH_SYSTEM: "synth",
    prompts.JUDGE_SYSTEM: "judge",
    prompts.REVISE_SYSTEM: "revise",
}


class FakeLLM:
    def __init__(
        self,
        latency: float = 0.2,
        transient_fail_rate: float = 0.0,
        broken_sections: tuple[str, ...] = (),
        broken_roles: tuple[str, ...] = (),
        seed: int = 0,
    ):
        self.latency = latency
        self.transient_fail_rate = transient_fail_rate
        self.broken_sections = set(broken_sections)
        self.broken_roles = set(broken_roles)
        self._rng = random.Random(seed)
        self._lock = threading.Lock()
        self.calls: list[str] = []

    def complete(self, prompt, *, system, schema=None, effort="medium") -> str:
        role = _ROLE[system]
        with self._lock:
            self.calls.append(role)
            flaky = self._rng.random() < self.transient_fail_rate
        time.sleep(self.latency)
        if role in self.broken_roles:
            raise InjectedTransientError(f"{role} unavailable (injected)")
        section = re.search(r"Section id: (\S+)", prompt)
        if section and section.group(1) in self.broken_sections:
            raise InjectedTransientError(f"529 overloaded for section {section.group(1)} (injected)")
        if flaky:
            raise InjectedTransientError("529 overloaded (injected, transient)")
        return getattr(self, f"_{role}")(prompt)

    def _planner(self, prompt: str) -> str:
        task = prompt.removeprefix("Task: ").strip()
        return json.dumps({"subtasks": [
            {"id": "context", "title": "Context", "instructions": f"Explain the background for: {task}"},
            {"id": "approach", "title": "Recommended approach", "instructions": "Describe the design."},
            {"id": "risks", "title": "Risks and mitigations", "instructions": "List the main risks."},
        ]})

    def _worker(self, prompt: str) -> str:
        title = re.search(r"Section title: (.+)", prompt).group(1)
        return f"## {title}\n\nOffline draft for '{title}'. Replace FakeLLM with ClaudeLLM for real content."

    def _synth(self, prompt: str) -> str:
        task = re.search(r"Task: (.+)", prompt).group(1)
        body = prompt.split("Sections:\n\n", 1)[1]
        gaps = "\n\n## Known gaps\n\nSome sections could not be generated." if "MISSING:" in body else ""
        return f"# {task}\n\n**Summary:** Offline brief assembled from parallel sections.\n\n{body}{gaps}"

    def _judge(self, prompt: str) -> str:
        criterion = re.search(r"Criterion: (\w+)", prompt).group(1)
        revised = "## Next steps" in prompt
        if criterion == "completeness" and "MISSING:" in prompt:
            return json.dumps({"score": 5, "feedback": "A required section is missing; it cannot be edited in."})
        if criterion == "completeness" and not revised:
            return json.dumps({"score": 6, "feedback": "Add a 'Next steps' section with owners and dates."})
        return json.dumps({"score": 9, "feedback": "Meets the bar."})

    def _revise(self, prompt: str) -> str:
        draft = prompt.split("<brief>\n", 1)[1].rsplit("\n</brief>", 1)[0]
        return draft + "\n\n## Next steps\n\n- Prototype the approach (owner: eng, 2 weeks)."
