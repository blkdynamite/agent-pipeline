"""LLM interface used by every agent node, plus the Claude implementation."""

from __future__ import annotations

import json
import os
from typing import Any, Protocol

DEFAULT_MODEL = os.environ.get("AGENT_PIPELINE_MODEL", "claude-opus-5-5")
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLM(Protocol):
    def complete(
        self, prompt: str, *, system: str, schema: dict[str, Any] | None = None, effort: str = "medium"
    ) -> str: ...


class LLMRefusal(RuntimeError):
    """Non-retryable: the model declined the request."""


class ClaudeLLM:
    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int = 16000):
        import anthropic

        self.client = anthropic.Anthropic(max_retries=0)  # retries are owned by resilience.py
        self.model = model
        self.max_tokens = max_tokens

    def complete(
        self, prompt: str, *, system: str, schema: dict[str, Any] | None = None, effort: str = "medium"
    ) -> str:
        output_config: dict[str, Any] = {"effort": effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config=output_config,
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise LLMRefusal(str(getattr(response, "stop_details", "")))
        return "".join(b.text for b in response.content if b.type == "text")


def complete_json(llm: LLM, prompt: str, *, system: str, schema: dict[str, Any], effort: str = "medium") -> Any:
    return json.loads(llm.complete(prompt, system=system, schema=schema, effort=effort))


def is_retryable(exc: BaseException) -> bool:
    """Rate limits, overload, 5xx, timeouts and connection drops are worth retrying; bad requests are not."""
    if isinstance(exc, (LLMRefusal, json.JSONDecodeError, KeyError, ValueError)):
        return False
    try:
        import anthropic
    except ImportError:  # pragma: no cover
        return True
    if isinstance(exc, (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError)):
        return True
    if isinstance(exc, anthropic.APIStatusError):
        return exc.status_code in (408, 409, 429, 529) or exc.status_code >= 500
    return True  # unknown / timeout / injected transient errors
