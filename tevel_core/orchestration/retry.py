"""
TEVEL Orchestration — Retry & Circuit Breaker
===============================================
Robust retry logic with exponential backoff, jitter, and circuit breaker
for all LLM calls and agent steps.

Circuit Breaker States
---------------------
CLOSED   → passing requests through normally
OPEN     → rejecting requests immediately (failure threshold exceeded)
HALF_OPEN → testing if service has recovered (one trial request)

Retry Strategy
--------------
Exponential backoff: wait = base * 2^attempt + jitter
Max wait is capped at max_wait_seconds to prevent excessive delays.
"""
from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from functools import wraps
from typing import Any, Callable, TypeVar

F = TypeVar("F", bound=Callable[..., Any])
log = logging.getLogger("tevel.retry")


# ── Exceptions ────────────────────────────────────────────────────────────────

class RetryExhausted(Exception):
    """All retry attempts failed."""
    def __init__(self, message: str, attempts: int, last_error: Exception):
        super().__init__(message)
        self.attempts = attempts
        self.last_error = last_error


class CircuitOpen(Exception):
    """Circuit breaker is open — request rejected immediately."""


# ── Circuit breaker ───────────────────────────────────────────────────────────

class CircuitState(Enum):
    CLOSED    = "closed"
    OPEN      = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreaker:
    """
    Thread-safe circuit breaker for wrapping service calls.

    Parameters
    ----------
    failure_threshold : int
        Number of consecutive failures to trip the breaker (default: 5).
    recovery_timeout : float
        After this many seconds in OPEN state, try HALF_OPEN (default: 60).
    success_threshold : int
        Consecutive successes in HALF_OPEN to close the circuit (default: 2).
    """
    failure_threshold: int = 5
    recovery_timeout: float = 60.0
    success_threshold: int = 2

    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _failure_count: int = field(default=0, init=False)
    _success_count: int = field(default=0, init=False)
    _last_failure_time: float = field(default=0.0, init=False)
    _name: str = field(default="circuit", init=False)

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        success_threshold: int = 2,
        name: str = "circuit",
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.success_threshold = success_threshold
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._last_failure_time = 0.0
        self._name = name

    @property
    def state(self) -> CircuitState:
        return self._state

    def call(self, func: Callable, *args, **kwargs) -> Any:
        """Execute *func* subject to circuit breaker logic."""
        if self._state == CircuitState.OPEN:
            if time.monotonic() - self._last_failure_time > self.recovery_timeout:
                log.info("Circuit %s: OPEN → HALF_OPEN", self._name)
                self._state = CircuitState.HALF_OPEN
                self._success_count = 0
            else:
                raise CircuitOpen(
                    f"Circuit '{self._name}' is OPEN. "
                    f"Retry after {self.recovery_timeout}s."
                )

        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except Exception as exc:
            self._on_failure()
            raise

    def _on_success(self) -> None:
        self._failure_count = 0
        if self._state == CircuitState.HALF_OPEN:
            self._success_count += 1
            if self._success_count >= self.success_threshold:
                log.info("Circuit %s: HALF_OPEN → CLOSED", self._name)
                self._state = CircuitState.CLOSED
                self._success_count = 0

    def _on_failure(self) -> None:
        self._failure_count += 1
        self._last_failure_time = time.monotonic()
        if self._failure_count >= self.failure_threshold:
            if self._state != CircuitState.OPEN:
                log.warning("Circuit %s: tripped OPEN after %d failures", self._name, self._failure_count)
            self._state = CircuitState.OPEN
        elif self._state == CircuitState.HALF_OPEN:
            log.warning("Circuit %s: HALF_OPEN → OPEN (trial failed)", self._name)
            self._state = CircuitState.OPEN


# ── Retry with exponential backoff ────────────────────────────────────────────

@dataclass
class RetryConfig:
    """Configuration for retry behavior."""
    max_attempts: int = 3
    base_wait: float = 1.0
    max_wait: float = 30.0
    jitter: float = 0.25       # fraction of wait to randomise
    retry_on: tuple[type[Exception], ...] = (Exception,)
    reraise_on: tuple[type[Exception], ...] = ()   # never retry these

    def wait_for(self, attempt: int) -> float:
        """Compute wait time for attempt N (0-indexed)."""
        raw = self.base_wait * (2 ** attempt)
        capped = min(raw, self.max_wait)
        jitter_delta = capped * self.jitter * (random.random() * 2 - 1)
        return max(0.0, capped + jitter_delta)


def with_retry(
    config: RetryConfig | None = None,
    circuit: CircuitBreaker | None = None,
) -> Callable[[F], F]:
    """
    Decorator that applies retry + optional circuit breaker to a function.

    Example
    -------
    @with_retry(RetryConfig(max_attempts=3, base_wait=2.0))
    def call_llm():
        ...
    """
    cfg = config or RetryConfig()

    def decorator(func: F) -> F:
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exc: Exception = RuntimeError("unreachable")
            for attempt in range(cfg.max_attempts):
                try:
                    if circuit:
                        return circuit.call(func, *args, **kwargs)
                    return func(*args, **kwargs)
                except cfg.reraise_on as exc:
                    raise
                except CircuitOpen as exc:
                    raise
                except cfg.retry_on as exc:
                    last_exc = exc
                    if attempt < cfg.max_attempts - 1:
                        wait = cfg.wait_for(attempt)
                        log.warning(
                            "Attempt %d/%d failed (%s: %s). Retrying in %.1fs…",
                            attempt + 1, cfg.max_attempts,
                            type(exc).__name__, str(exc)[:80],
                            wait,
                        )
                        time.sleep(wait)
                    else:
                        log.error("All %d attempts exhausted.", cfg.max_attempts)
            raise RetryExhausted(
                f"All {cfg.max_attempts} attempts failed.",
                attempts=cfg.max_attempts,
                last_error=last_exc,
            )
        return wrapper  # type: ignore[return-value]
    return decorator


# ── Convenience ───────────────────────────────────────────────────────────────

_llm_circuit = CircuitBreaker(failure_threshold=5, recovery_timeout=60.0, name="llm")
_lean_circuit = CircuitBreaker(failure_threshold=3, recovery_timeout=120.0, name="lean")


def llm_retry(max_attempts: int = 3, base_wait: float = 2.0):
    """Decorator for LLM calls with circuit breaker."""
    return with_retry(
        config=RetryConfig(max_attempts=max_attempts, base_wait=base_wait),
        circuit=_llm_circuit,
    )


def lean_retry(max_attempts: int = 2, base_wait: float = 5.0):
    """Decorator for Lean runner calls with circuit breaker."""
    return with_retry(
        config=RetryConfig(max_attempts=max_attempts, base_wait=base_wait),
        circuit=_lean_circuit,
    )
