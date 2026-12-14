"""Hard limits on one run, enforced rather than monitored.

An agent loop without a budget is a cost incident waiting for a trigger: a
malformed alert that makes extraction retry forever, or a storm of four
hundred signals each spending a model call. The meter here is charged before
each unit of work and raises the moment a limit would be crossed, so the
run halts in a known state instead of finishing expensively.

Time is read through an injected clock so tests can drive it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Budget", "BudgetExceeded", "BudgetMeter"]


class BudgetExceeded(RuntimeError):
    def __init__(self, limit: str, used: float, cap: float) -> None:
        super().__init__(f"budget exceeded: {limit} would reach {used:g} (cap {cap:g})")
        self.limit = limit
        self.used = used
        self.cap = cap


@dataclass(frozen=True, slots=True)
class Budget:
    max_model_calls: int = 4
    max_tokens: int = 20_000
    max_seconds: float = 60.0
    max_actions: int = 12

    def __post_init__(self) -> None:
        for name in ("max_model_calls", "max_tokens", "max_seconds", "max_actions"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass
class BudgetMeter:
    budget: Budget = field(default_factory=Budget)
    clock: Callable[[], float] = time.monotonic
    model_calls: int = 0
    tokens: int = 0
    actions: int = 0
    _started: float | None = None

    def start(self) -> None:
        self._started = self.clock()

    @property
    def elapsed(self) -> float:
        return 0.0 if self._started is None else self.clock() - self._started

    def check_time(self) -> None:
        if self.elapsed > self.budget.max_seconds:
            raise BudgetExceeded("seconds", self.elapsed, self.budget.max_seconds)

    def charge_model_call(self, tokens: int) -> None:
        self.check_time()
        if self.model_calls + 1 > self.budget.max_model_calls:
            raise BudgetExceeded(
                "model_calls", self.model_calls + 1, self.budget.max_model_calls
            )
        if self.tokens + tokens > self.budget.max_tokens:
            raise BudgetExceeded("tokens", self.tokens + tokens, self.budget.max_tokens)
        self.model_calls += 1
        self.tokens += tokens

    def charge_actions(self, count: int) -> None:
        self.check_time()
        if self.actions + count > self.budget.max_actions:
            raise BudgetExceeded(
                "actions", self.actions + count, self.budget.max_actions
            )
        self.actions += count

    def as_record(self) -> dict[str, Any]:
        return {
            "model_calls": self.model_calls,
            "tokens": self.tokens,
            "actions": self.actions,
            "elapsed_seconds": round(self.elapsed, 3),
            "limits": {
                "max_model_calls": self.budget.max_model_calls,
                "max_tokens": self.budget.max_tokens,
                "max_seconds": self.budget.max_seconds,
                "max_actions": self.budget.max_actions,
            },
        }
