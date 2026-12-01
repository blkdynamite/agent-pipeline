"""Retry with exponential backoff + jitter, per-attempt timeout, and a circuit breaker."""

from __future__ import annotations

import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Callable, TypeVar

from .llm import is_retryable

T = TypeVar("T")


class StepTimeout(TimeoutError):
    pass


class CircuitOpen(RuntimeError):
    pass


@dataclass
class CircuitBreaker:
    """Stops hammering a failing dependency: after ``threshold`` consecutive failures every call
    fails fast for ``cooldown`` seconds, then one trial call is allowed through (half-open)."""

    threshold: int = 5
    cooldown: float = 30.0
    _failures: int = 0
    _opened_at: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def before_call(self) -> None:
        with self._lock:
            if self._opened_at is None:
                return
            if time.monotonic() - self._opened_at < self.cooldown:
                raise CircuitOpen("circuit open: dependency is failing, failing fast")
            self._opened_at = None  # half-open: let one call through

    def record(self, ok: bool) -> None:
        with self._lock:
            if ok:
                self._failures = 0
                return
            self._failures += 1
            if self._failures >= self.threshold:
                self._opened_at = time.monotonic()


@dataclass
class RetryConfig:
    attempts: int = 3
    base_delay: float = 0.5
    max_delay: float = 8.0
    timeout: float | None = 120.0


@dataclass
class CallOutcome:
    ok: bool
    value: object = None
    error: str = ""
    attempts: int = 0


_pool = ThreadPoolExecutor(max_workers=32, thread_name_prefix="llm-call")


def call_with_retry(
    fn: Callable[[], T],
    cfg: RetryConfig,
    breaker: CircuitBreaker | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> CallOutcome:
    """Never raises: returns a CallOutcome so the graph can record the failure and keep going."""
    last_error = ""
    for attempt in range(1, cfg.attempts + 1):
        try:
            if breaker:
                breaker.before_call()
            future = _pool.submit(fn)
            try:
                value = future.result(timeout=cfg.timeout)
            except FutureTimeout as exc:
                future.cancel()
                raise StepTimeout(f"timed out after {cfg.timeout}s") from exc
            if breaker:
                breaker.record(True)
            return CallOutcome(True, value, attempts=attempt)
        except CircuitOpen as exc:
            return CallOutcome(False, error=str(exc), attempts=attempt)
        except Exception as exc:  # noqa: BLE001 - classify below
            if breaker:
                breaker.record(False)
            last_error = f"{type(exc).__name__}: {exc}"
            if not is_retryable(exc) or attempt == cfg.attempts:
                return CallOutcome(False, error=last_error, attempts=attempt)
            delay = min(cfg.max_delay, cfg.base_delay * 2 ** (attempt - 1))
            sleep(delay * (0.5 + random.random() / 2))  # jitter avoids synchronized retries
    return CallOutcome(False, error=last_error, attempts=cfg.attempts)
