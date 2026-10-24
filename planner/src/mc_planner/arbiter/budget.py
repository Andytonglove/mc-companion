"""Rolling inference budget, price table and the shared concurrency limiter.

Spec 8.5: a daemon shares one ``BudgetLedger`` and one ``InferenceLimiter``
(rolling 3600 s window, default $1, 60 RPM, concurrency 1).  Every model
attempt reserves atomically *before* the request; the amount compared against
the cap is ``spent + inflight + reserved``.  Cancellation, HTTP errors, bad
JSON and transport errors all settle conservatively instead of releasing the
reservation, because a failed attempt may still have been billed upstream.

Usage is only trusted when both ``prompt_tokens`` and ``completion_tokens``
are non-bool non-negative integers; otherwise the request is charged the
conservative estimate (UTF-8 JSON bytes + 128 for the prompt, the output cap
for the completion - this is not a tokenizer, as the spec states).

Prices are USD per million tokens.  Resolution order is exact model match,
then the longest family prefix, then the configured default.  Unfinished
reservations become spent estimates when a checkpoint is restored.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping

from ..protocol import is_int, is_number

DEFAULT_WINDOW_SECONDS = 3600.0
DEFAULT_BUDGET_USD = 1.0
DEFAULT_RPM = 60
DEFAULT_CONCURRENCY = 1
DEFAULT_LIMITER_FACTORY_CONCURRENCY = 2
PROMPT_OVERHEAD_TOKENS = 128
_DEBT_EPSILON = 1e-12


class BudgetError(RuntimeError):
    """Base class for budget/limiter refusals."""


class BudgetExceeded(BudgetError):
    """No room for another reservation inside the rolling cap."""


class RateLimitError(BudgetError):
    """RPM/concurrency slot could not be acquired before the deadline."""


@dataclass(frozen=True)
class Price:
    input_usd_per_m: float
    output_usd_per_m: float

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.input_usd_per_m
            + completion_tokens * self.output_usd_per_m
        ) / 1_000_000.0

    def __post_init__(self) -> None:
        if not is_number(self.input_usd_per_m) or self.input_usd_per_m < 0:
            raise ValueError("input price must be a finite non-negative number")
        if not is_number(self.output_usd_per_m) or self.output_usd_per_m < 0:
            raise ValueError("output price must be a finite non-negative number")


class PriceTable:
    """Exact model -> longest family prefix -> default price resolution."""

    def __init__(
        self,
        entries: Mapping[str, Price | tuple[float, float]] | None = None,
        default: Price | tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self._entries: dict[str, Price] = {}
        for model, price in (entries or {}).items():
            self._entries[str(model).lower()] = (
                price if isinstance(price, Price) else Price(*price)
            )
        self._default = default if isinstance(default, Price) else Price(*default)

    @property
    def default(self) -> Price:
        return self._default

    def entries(self) -> dict[str, tuple[float, float]]:
        return {
            model: (price.input_usd_per_m, price.output_usd_per_m)
            for model, price in self._entries.items()
        }

    @staticmethod
    def _family_match(entry: str, model: str) -> bool:
        if model == entry:
            return True
        if not model.startswith(entry):
            return False
        return len(model) > len(entry) and model[len(entry)] in "-_.:/"

    def price_for(self, model: str | None) -> Price:
        if not isinstance(model, str) or not model:
            return self._default
        lowered = model.lower()
        if lowered in self._entries:
            return self._entries[lowered]
        best: tuple[int, Price] | None = None
        for entry, price in self._entries.items():
            if self._family_match(entry, lowered):
                if best is None or len(entry) > best[0]:
                    best = (len(entry), price)
        return best[1] if best is not None else self._default


def valid_usage(usage: Any) -> bool:
    """Only trust non-bool, non-negative integer token counts (spec 8.5)."""
    if not isinstance(usage, Mapping):
        return False
    return (
        is_int(usage.get("prompt_tokens"))
        and usage["prompt_tokens"] >= 0
        and is_int(usage.get("completion_tokens"))
        and usage["completion_tokens"] >= 0
    )


@dataclass
class Reservation:
    reservation_id: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    usd: float
    created_at: float
    settled: bool = False
    settled_usd: float | None = None
    outcome: str | None = None

    def to_state(self) -> dict[str, Any]:
        return {
            "reservationId": self.reservation_id,
            "model": self.model,
            "promptTokens": self.prompt_tokens,
            "completionTokens": self.completion_tokens,
            "usd": self.usd,
            "createdAt": self.created_at,
            "settled": self.settled,
            "settledUsd": self.settled_usd,
            "outcome": self.outcome,
        }


@dataclass
class _Entry:
    ts: float
    usd: float
    model: str


class BudgetLedger:
    """Thread-safe rolling budget shared by plan and judge inference."""

    def __init__(
        self,
        *,
        limit_usd: float = DEFAULT_BUDGET_USD,
        window_seconds: float = DEFAULT_WINDOW_SECONDS,
        prices: PriceTable | None = None,
        clock=time.time,
    ) -> None:
        if not is_number(limit_usd) or limit_usd < 0:
            raise ValueError("budget limit must be a finite non-negative number")
        if not is_number(window_seconds) or window_seconds <= 0:
            raise ValueError("budget window must be > 0 seconds")
        self.limit_usd = float(limit_usd)
        self.window_seconds = float(window_seconds)
        self.prices = prices or PriceTable()
        self._clock = clock
        self._lock = threading.RLock()
        self._entries: list[_Entry] = []
        self._inflight: dict[str, Reservation] = {}
        self._by_model: dict[str, float] = {}
        self._attempts = 0
        self._settled_count = 0

    # -- inspection ---------------------------------------------------------
    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        if self._entries and self._entries[0].ts < cutoff:
            self._entries = [entry for entry in self._entries if entry.ts >= cutoff]

    def rolling_spent_usd(self) -> float:
        with self._lock:
            self._prune(self._clock())
            return sum(entry.usd for entry in self._entries)

    def inflight_usd(self) -> float:
        with self._lock:
            return sum(item.usd for item in self._inflight.values())

    def total_spent_usd(self) -> float:
        with self._lock:
            return sum(self._by_model.values())

    def by_model(self) -> dict[str, float]:
        with self._lock:
            return dict(self._by_model)

    @property
    def attempts(self) -> int:
        with self._lock:
            return self._attempts

    def available_usd(self) -> float:
        with self._lock:
            self._prune(self._clock())
            spent = sum(entry.usd for entry in self._entries)
            inflight = sum(item.usd for item in self._inflight.values())
            return max(0.0, self.limit_usd - spent - inflight)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "limitUsd": self.limit_usd,
                "windowSeconds": self.window_seconds,
                "rollingSpentUsd": round(self.rolling_spent_usd(), 9),
                "inflightUsd": round(self.inflight_usd(), 9),
                "totalSpentUsd": round(self.total_spent_usd(), 9),
                "attempts": self._attempts,
                "inflight": len(self._inflight),
                "byModel": {model: round(cost, 9) for model, cost in self._by_model.items()},
            }

    # -- reservations -------------------------------------------------------
    def estimate_tokens(
        self, prompt_bytes: int, completion_tokens: int
    ) -> tuple[int, int]:
        """Conservative byte-based estimate; explicitly not a tokenizer."""
        if not is_int(prompt_bytes) or prompt_bytes < 0:
            raise ValueError("prompt_bytes must be a non-negative integer")
        if not is_int(completion_tokens) or completion_tokens < 0:
            raise ValueError("completion_tokens must be a non-negative integer")
        return prompt_bytes + PROMPT_OVERHEAD_TOKENS, completion_tokens

    def estimate_cost(
        self, model: str, prompt_bytes: int, completion_tokens: int
    ) -> float:
        prompt_tokens, completion = self.estimate_tokens(prompt_bytes, completion_tokens)
        return self.prices.price_for(model).cost(prompt_tokens, completion)

    def reserve(
        self,
        *,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        reservation_id: str | None = None,
    ) -> Reservation:
        """Atomically reserve estimated cost for one model attempt.

        Raises :class:`BudgetExceeded` when the estimate would push
        ``spent + inflight`` above the rolling cap.
        """
        if not is_int(prompt_tokens) or prompt_tokens < 0:
            raise ValueError("prompt_tokens must be a non-negative integer")
        if not is_int(completion_tokens) or completion_tokens < 0:
            raise ValueError("completion_tokens must be a non-negative integer")
        estimate = self.prices.price_for(model).cost(prompt_tokens, completion_tokens)
        with self._lock:
            now = self._clock()
            self._prune(now)
            spent = sum(entry.usd for entry in self._entries)
            inflight = sum(item.usd for item in self._inflight.values())
            projected = spent + inflight + estimate
            if projected > self.limit_usd + _DEBT_EPSILON:
                raise BudgetExceeded(
                    f"budget exhausted: spent={spent:.6f} inflight={inflight:.6f} "
                    f"estimate={estimate:.6f} limit={self.limit_usd:.6f}"
                )
            reservation = Reservation(
                reservation_id=reservation_id or f"res-{uuid.uuid4().hex[:16]}",
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                usd=estimate,
                created_at=now,
            )
            self._inflight[reservation.reservation_id] = reservation
            self._attempts += 1
            return reservation

    def settle(
        self,
        reservation: Reservation,
        *,
        usage: Mapping[str, Any] | None = None,
        outcome: str = "ok",
    ) -> float:
        """Settle a reservation; uncertain outcomes keep the reserved charge."""
        with self._lock:
            current = self._inflight.pop(reservation.reservation_id, None)
            if current is None:
                if reservation.settled:
                    return float(reservation.settled_usd or 0.0)
                # A restored (crashed) reservation is already spent; settle is a
                # no-op but must not double charge.
                return 0.0
            if valid_usage(usage):
                charge = self.prices.price_for(reservation.model).cost(
                    int(usage["prompt_tokens"]), int(usage["completion_tokens"])
                )
            else:
                charge = current.usd
            now = self._clock()
            current.settled = True
            current.settled_usd = charge
            current.outcome = outcome
            self._entries.append(_Entry(ts=now, usd=charge, model=current.model))
            self._by_model[current.model] = (
                self._by_model.get(current.model, 0.0) + charge
            )
            self._settled_count += 1
            return charge

    # -- persistence --------------------------------------------------------
    def export_state(self) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            self._prune(now)
            return {
                "windowSeconds": self.window_seconds,
                "limitUsd": self.limit_usd,
                "entries": [
                    [entry.ts, entry.usd, entry.model] for entry in self._entries
                ],
                "byModel": dict(self._by_model),
                "inflight": [item.to_state() for item in self._inflight.values()],
                "attempts": self._attempts,
            }

    def restore_state(self, state: Mapping[str, Any] | None) -> None:
        """Restore persisted spend; unfinished reservations become spent.

        The configured cap/window win over the checkpoint values (a user may
        deliberately restart with a different budget).  RPM and semaphore
        occupancy are deliberately not persisted.

        Known gap: a reservation is only persisted at the next checkpoint
        write, so a hard crash between reserve and that write loses the
        estimate for that single attempt (the model call may still be billed).
        """
        with self._lock:
            self._entries = []
            self._inflight = {}
            self._by_model = {}
            self._attempts = 0
            if not isinstance(state, Mapping):
                return
            # The rolling cap and window are configuration owned by the current
            # process/environment; only spend is restored from the checkpoint.
            if is_int(state.get("attempts")) and state["attempts"] >= 0:
                self._attempts = int(state["attempts"])
            now = self._clock()
            for raw in state.get("entries") or []:
                if (
                    isinstance(raw, (list, tuple))
                    and len(raw) == 3
                    and is_number(raw[0])
                    and is_number(raw[1])
                    and isinstance(raw[2], str)
                ):
                    self._entries.append(_Entry(float(raw[0]), float(raw[1]), raw[2]))
            by_model = state.get("byModel")
            if isinstance(by_model, Mapping):
                for model, cost in by_model.items():
                    if isinstance(model, str) and is_number(cost):
                        self._by_model[model] = float(cost)
            # Unfinished reservations are charged as spent estimates; the actual
            # upstream charge is unknown after a crash.
            for raw in state.get("inflight") or []:
                if not isinstance(raw, Mapping):
                    continue
                model = raw.get("model") if isinstance(raw.get("model"), str) else "unknown"
                usd = raw.get("usd")
                if not is_number(usd) or usd < 0:
                    continue
                self._entries.append(_Entry(now, float(usd), model))
                self._by_model[model] = self._by_model.get(model, 0.0) + float(usd)
            self._prune(now)


class InferenceLimiter:
    """Shared RPM + concurrency gate (semaphore plus sliding 60 s window)."""

    def __init__(
        self,
        *,
        rpm: int = DEFAULT_RPM,
        concurrency: int = DEFAULT_CONCURRENCY,
        clock=time.monotonic,
        sleep=time.sleep,
    ) -> None:
        if not is_int(rpm) or rpm <= 0:
            raise ValueError("rpm must be a positive integer")
        if not is_int(concurrency) or concurrency <= 0:
            raise ValueError("concurrency must be a positive integer")
        self.rpm = rpm
        self.concurrency = concurrency
        self._semaphore = threading.BoundedSemaphore(concurrency)
        self._lock = threading.Lock()
        self._window: deque[float] = deque()
        self._clock = clock
        self._sleep = sleep
        self._in_use = 0

    def _prune(self, now: float) -> None:
        cutoff = now - 60.0
        while self._window and self._window[0] < cutoff:
            self._window.popleft()

    def _has_rpm_room(self, now: float) -> bool:
        self._prune(now)
        return len(self._window) < self.rpm

    def acquire(self, deadline: float | None = None, *, max_wait_s: float = 30.0) -> None:
        """Block until a slot is available or the deadline expires."""
        clock = self._clock
        if deadline is None:
            deadline = clock() + max_wait_s
        while True:
            remaining = deadline - clock()
            if remaining <= 0:
                raise RateLimitError("deadline exceeded while waiting for an inference slot")
            with self._lock:
                rpm_ok = self._has_rpm_room(clock())
            if not rpm_ok:
                self._sleep(min(0.05, max(remaining, 0.001)))
                continue
            acquired = self._semaphore.acquire(timeout=min(remaining, 0.2))
            if not acquired:
                continue
            with self._lock:
                now = clock()
                if not self._has_rpm_room(now):
                    self._semaphore.release()
                    continue
                self._window.append(now)
                self._in_use += 1
            return

    def release(self) -> None:
        with self._lock:
            if self._in_use > 0:
                self._in_use -= 1
        self._semaphore.release()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            self._prune(now)
            return {
                "rpm": self.rpm,
                "concurrency": self.concurrency,
                "inUse": self._in_use,
                "windowCount": len(self._window),
            }

    def __enter__(self) -> "InferenceLimiter":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def create_limiter(
    *, concurrency: int = DEFAULT_LIMITER_FACTORY_CONCURRENCY, rpm: int = DEFAULT_RPM
) -> InferenceLimiter:
    """Factory used for standalone helpers; the daemon passes a shared one."""
    return InferenceLimiter(concurrency=concurrency, rpm=rpm)


__all__ = [
    "BudgetError",
    "BudgetExceeded",
    "RateLimitError",
    "Price",
    "PriceTable",
    "Reservation",
    "BudgetLedger",
    "InferenceLimiter",
    "create_limiter",
    "valid_usage",
    "DEFAULT_BUDGET_USD",
    "DEFAULT_RPM",
    "DEFAULT_CONCURRENCY",
    "DEFAULT_WINDOW_SECONDS",
]
