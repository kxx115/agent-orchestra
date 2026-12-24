"""Guardrails: rate limiting, retries, circuit breaking, and run budgets.

Everything here is deterministic and testable: clocks and sleepers are
injectable, and backoff jitter is seeded, so tests never wait on real time.
"""
from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, TypeVar

T = TypeVar("T")


class GuardrailError(Exception):
    """Base class for guardrail violations."""


class BudgetExceeded(GuardrailError):
    """A hard run budget (steps / tool calls / retries / wall clock) ran out."""


class RateLimitExceeded(GuardrailError):
    """The token bucket could not grant a token within the wait budget."""


class CircuitOpen(GuardrailError):
    """The circuit breaker is open; calls fail fast until the cooldown ends."""


class TransientError(Exception):
    """Retryable failure (timeout, 429, 5xx, flaky tool)."""


class FatalError(Exception):
    """Non-retryable failure (bad input, auth, validation). Never retried."""


def classify(exc: BaseException) -> str:
    """Return 'retryable' or 'fatal' for an exception.

    Unknown exceptions are treated as fatal: retrying an unclassified bug
    only multiplies side effects.
    """
    if isinstance(exc, (TransientError, TimeoutError, ConnectionError)):
        return "retryable"
    if isinstance(exc, (FatalError, ValueError, KeyError, TypeError, GuardrailError)):
        return "fatal"
    return "fatal"


class TokenBucket:
    """Thread-safe token-bucket rate limiter with an injectable clock."""

    def __init__(
        self,
        capacity: float = 10.0,
        refill_per_second: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if capacity <= 0 or refill_per_second <= 0:
            raise ValueError("capacity and refill_per_second must be positive")
        self.capacity = capacity
        self.refill = refill_per_second
        self._clock = clock
        self._sleep = sleeper
        self._tokens = capacity
        self._updated = clock()
        self._lock = threading.Lock()

    def _refill_locked(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._updated)
        self._tokens = min(self.capacity, self._tokens + elapsed * self.refill)
        self._updated = now

    def try_acquire(self, tokens: float = 1.0) -> bool:
        with self._lock:
            self._refill_locked()
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    def acquire(self, tokens: float = 1.0, max_wait: float = 5.0) -> float:
        """Block (via the injected sleeper) until a token is available.

        Returns the seconds waited. Raises RateLimitExceeded past max_wait.
        """
        waited = 0.0
        while True:
            with self._lock:
                self._refill_locked()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return waited
                deficit = tokens - self._tokens
                wait = deficit / self.refill
            if waited + wait > max_wait:
                raise RateLimitExceeded(
                    f"rate limit: need {wait:.3f}s more, wait budget {max_wait:.3f}s"
                )
            self._sleep(wait)
            waited += wait

    @property
    def available(self) -> float:
        with self._lock:
            self._refill_locked()
            return self._tokens


@dataclass
class RetryPolicy:
    """Exponential backoff with seeded jitter, per error class."""

    max_attempts: int = 3
    base_delay: float = 0.1
    max_delay: float = 2.0
    multiplier: float = 2.0
    seed: int = 42
    sleeper: Callable[[float], None] = time.sleep
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self._rng = random.Random(self.seed)

    def delay_for(self, attempt: int) -> float:
        """Delay before retry number `attempt` (1-based)."""
        raw = min(self.max_delay, self.base_delay * (self.multiplier ** (attempt - 1)))
        return raw * (0.5 + self._rng.random() * 0.5)  # jitter in [50%, 100%]

    def run(
        self,
        fn: Callable[[], T],
        on_retry: Optional[Callable[[int, BaseException, float], None]] = None,
    ) -> T:
        last: Optional[BaseException] = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                return fn()
            except BaseException as exc:  # noqa: BLE001 - re-raised below
                last = exc
                if classify(exc) != "retryable" or attempt == self.max_attempts:
                    raise
                delay = self.delay_for(attempt)
                if on_retry is not None:
                    on_retry(attempt, exc, delay)
                self.sleeper(delay)
        assert last is not None  # pragma: no cover
        raise last


class CircuitBreaker:
    """Fail fast after repeated failures; half-open probe after cooldown."""

    def __init__(
        self,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.threshold = failure_threshold
        self.cooldown = cooldown_seconds
        self._clock = clock
        self._failures = 0
        self._opened_at: Optional[float] = None
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if self._clock() - self._opened_at >= self.cooldown:
                return "half_open"
            return "open"

    def before_call(self) -> None:
        if self.state == "open":
            raise CircuitOpen("circuit breaker open; failing fast until cooldown ends")

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.threshold:
                self._opened_at = self._clock()


@dataclass
class Budget:
    """Hard caps for one run. Exceeding any cap aborts with BudgetExceeded."""

    max_steps: int = 12
    max_tool_calls: int = 24
    max_retries: int = 8
    max_wall_seconds: float = 60.0
    clock: Callable[[], float] = time.monotonic
    _started: float = field(init=False, repr=False)
    steps_used: int = field(default=0, init=False)
    tool_calls_used: int = field(default=0, init=False)
    retries_used: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._started = self.clock()

    def _check_wall(self) -> None:
        if self.clock() - self._started > self.max_wall_seconds:
            raise BudgetExceeded(f"wall-clock budget {self.max_wall_seconds}s exceeded")

    def use_step(self) -> None:
        self._check_wall()
        self.steps_used += 1
        if self.steps_used > self.max_steps:
            raise BudgetExceeded(f"step budget {self.max_steps} exceeded")

    def use_tool_call(self) -> None:
        self._check_wall()
        self.tool_calls_used += 1
        if self.tool_calls_used > self.max_tool_calls:
            raise BudgetExceeded(f"tool-call budget {self.max_tool_calls} exceeded")

    def use_retry(self) -> None:
        self.retries_used += 1
        if self.retries_used > self.max_retries:
            raise BudgetExceeded(f"retry budget {self.max_retries} exceeded")

    def snapshot(self) -> dict:
        return {
            "steps_used": self.steps_used,
            "max_steps": self.max_steps,
            "tool_calls_used": self.tool_calls_used,
            "max_tool_calls": self.max_tool_calls,
            "retries_used": self.retries_used,
            "max_retries": self.max_retries,
            "elapsed_seconds": round(self.clock() - self._started, 4),
            "max_wall_seconds": self.max_wall_seconds,
        }
