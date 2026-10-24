"""Budget ledger, price table and limiter tests (spec 8.5)."""

from __future__ import annotations

import pytest

from mc_planner.arbiter.budget import (
    BudgetExceeded,
    BudgetLedger,
    InferenceLimiter,
    Price,
    PriceTable,
    RateLimitError,
    create_limiter,
    valid_usage,
)


class FakeTime:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += max(0.0, seconds)

    def advance(self, seconds: float) -> None:
        self.now += seconds


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------


def test_price_table_exact_match_wins():
    table = PriceTable(
        {"deepseek-v4": (1.0, 2.0), "deepseek": (0.5, 1.0)}, default=(9.0, 9.0)
    )
    assert table.price_for("deepseek-v4") == Price(1.0, 2.0)


def test_price_table_longest_family_prefix_wins():
    table = PriceTable(
        {"deepseek": (0.5, 1.0), "deepseek-v4": (1.0, 2.0)}, default=(9.0, 9.0)
    )
    assert table.price_for("deepseek-v4.1-flash") == Price(1.0, 2.0)
    assert table.price_for("deepseek-v4.1-flash".replace("v4", "v3")) == Price(0.5, 1.0)


def test_price_table_family_requires_a_boundary():
    table = PriceTable({"deepseek": (0.5, 1.0)}, default=(9.0, 9.0))
    assert table.price_for("deepseekx") == Price(9.0, 9.0)
    assert table.price_for("my-deepseek") == Price(9.0, 9.0)
    assert table.price_for("DeepSeek-V4") == Price(0.5, 1.0)


def test_price_table_default_for_unknown_model():
    table = PriceTable({}, default=(0.1, 0.2))
    assert table.price_for("anything") == Price(0.1, 0.2)
    assert table.price_for(None) == Price(0.1, 0.2)


def test_price_cost_math():
    price = Price(0.5, 1.5)
    assert price.cost(1_000_000, 0) == pytest.approx(0.5)
    assert price.cost(0, 1_000_000) == pytest.approx(1.5)
    assert price.cost(2_000_000, 2_000_000) == pytest.approx(4.0)


def test_price_rejects_negative_or_non_finite():
    with pytest.raises(ValueError):
        Price(-1, 0)
    with pytest.raises(ValueError):
        Price(float("nan"), 0)


# ---------------------------------------------------------------------------
# Usage validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "usage,expected",
    [
        ({"prompt_tokens": 1, "completion_tokens": 2}, True),
        ({"prompt_tokens": 0, "completion_tokens": 0}, True),
        ({"prompt_tokens": 1}, False),
        ({"completion_tokens": 2}, False),
        ({"prompt_tokens": True, "completion_tokens": 2}, False),
        ({"prompt_tokens": 1, "completion_tokens": False}, False),
        ({"prompt_tokens": -1, "completion_tokens": 2}, False),
        ({"prompt_tokens": 1.5, "completion_tokens": 2}, False),
        ({"prompt_tokens": "1", "completion_tokens": 2}, False),
        (None, False),
        ([], False),
    ],
)
def test_valid_usage_matrix(usage, expected):
    assert valid_usage(usage) is expected


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------


def ledger(limit=1.0, in_price=1.0, out_price=2.0, clock=None):
    return BudgetLedger(
        limit_usd=limit,
        prices=PriceTable({"m": (in_price, out_price)}, default=(in_price, out_price)),
        clock=clock or FakeTime().clock,
    )


def test_reserve_checks_spent_plus_inflight_plus_estimate():
    book = ledger(limit=1.0)
    first = book.reserve(model="m", prompt_tokens=400_000, completion_tokens=0)  # $0.4
    assert first.usd == pytest.approx(0.4)
    book.reserve(model="m", prompt_tokens=500_000, completion_tokens=0)  # $0.5
    with pytest.raises(BudgetExceeded):
        book.reserve(model="m", prompt_tokens=200_000, completion_tokens=0)


def test_settle_with_valid_usage_uses_actual_tokens():
    time = FakeTime()
    book = ledger(clock=time.clock)
    reservation = book.reserve(model="m", prompt_tokens=1_000_000, completion_tokens=0)
    assert reservation.usd == pytest.approx(1.0)
    charge = book.settle(
        reservation, usage={"prompt_tokens": 500_000, "completion_tokens": 0}, outcome="ok"
    )
    assert charge == pytest.approx(0.5)
    assert book.rolling_spent_usd() == pytest.approx(0.5)
    assert book.by_model() == {"m": pytest.approx(0.5)}
    assert book.inflight_usd() == 0.0


def test_settle_without_valid_usage_charges_the_estimate():
    book = ledger()
    reservation = book.reserve(model="m", prompt_tokens=250_000, completion_tokens=0)
    charge = book.settle(reservation, usage={"prompt_tokens": 1}, outcome="bad_json")
    assert charge == pytest.approx(0.25)
    assert book.rolling_spent_usd() == pytest.approx(0.25)


def test_settle_actual_over_estimate_creates_debt():
    book = ledger(limit=1.0)
    reservation = book.reserve(model="m", prompt_tokens=10, completion_tokens=0)
    charge = book.settle(
        reservation,
        usage={"prompt_tokens": 2_000_000, "completion_tokens": 0},
        outcome="ok",
    )
    assert charge == pytest.approx(2.0)
    with pytest.raises(BudgetExceeded):
        book.reserve(model="m", prompt_tokens=1, completion_tokens=0)


def test_rolling_window_frees_old_spend():
    time = FakeTime()
    book = ledger(limit=1.0, clock=time.clock)
    reservation = book.reserve(model="m", prompt_tokens=1_000_000, completion_tokens=0)
    book.settle(reservation, usage=None)
    with pytest.raises(BudgetExceeded):
        book.reserve(model="m", prompt_tokens=1, completion_tokens=0)
    time.advance(3601)
    assert book.rolling_spent_usd() == 0.0
    book.reserve(model="m", prompt_tokens=1, completion_tokens=0)


def test_window_does_not_forget_total_by_model():
    time = FakeTime()
    book = ledger(limit=1.0, clock=time.clock)
    reservation = book.reserve(model="m", prompt_tokens=1_000_000, completion_tokens=0)
    book.settle(reservation, usage=None)
    time.advance(7200)
    assert book.rolling_spent_usd() == 0.0
    assert book.total_spent_usd() == pytest.approx(1.0)


def test_zero_limit_allows_only_zero_cost_estimates():
    free = BudgetLedger(
        limit_usd=0.0, prices=PriceTable({"local": (0.0, 0.0)}, default=(0.0, 0.0))
    )
    reservation = free.reserve(model="local", prompt_tokens=100, completion_tokens=10)
    assert reservation.usd == 0.0
    paid = BudgetLedger(limit_usd=0.0, prices=PriceTable({}, default=(1.0, 1.0)))
    with pytest.raises(BudgetExceeded):
        paid.reserve(model="x", prompt_tokens=1, completion_tokens=0)


def test_estimate_includes_byte_overhead_and_output_cap():
    book = ledger()
    prompt, completion = book.estimate_tokens(1000, 700)
    assert prompt == 1128
    assert completion == 700
    assert book.estimate_cost("m", 1000, 700) == pytest.approx(
        (1128 * 1.0 + 700 * 2.0) / 1_000_000
    )


def test_reserve_rejects_invalid_token_counts():
    book = ledger()
    with pytest.raises(ValueError):
        book.reserve(model="m", prompt_tokens=-1, completion_tokens=0)
    with pytest.raises(ValueError):
        book.reserve(model="m", prompt_tokens=1, completion_tokens=1.5)


def test_attempt_counter_tracks_reservations():
    book = ledger()
    assert book.attempts == 0
    reservation = book.reserve(model="m", prompt_tokens=10, completion_tokens=0)
    assert book.attempts == 1
    book.settle(reservation)
    assert book.attempts == 1


def test_export_restore_persists_spend_and_charges_unfinished_reservations():
    time = FakeTime()
    book = ledger(limit=2.0, clock=time.clock)
    settled = book.reserve(model="m", prompt_tokens=100_000, completion_tokens=0)
    book.settle(settled, usage={"prompt_tokens": 100_000, "completion_tokens": 0})
    unfinished = book.reserve(model="m", prompt_tokens=200_000, completion_tokens=0)
    state = book.export_state()
    assert state["inflight"][0]["reservationId"] == unfinished.reservation_id

    restored = BudgetLedger(
        limit_usd=2.0,
        prices=PriceTable({"m": (1.0, 2.0)}),
        clock=time.clock,
    )
    restored.restore_state(state)
    # 0.1 settled + 0.2 unfinished-as-spent
    assert restored.rolling_spent_usd() == pytest.approx(0.3)
    assert restored.by_model() == {"m": pytest.approx(0.3)}
    assert restored.inflight_usd() == 0.0


def test_restore_keeps_the_configured_cap_and_window():
    book = ledger(limit=1.0)
    state = book.export_state()
    state["limitUsd"] = 999.0
    state["windowSeconds"] = 10.0
    restored = ledger(limit=2.0, clock=FakeTime().clock)
    restored.restore_state(state)
    assert restored.limit_usd == 2.0
    assert restored.window_seconds == 3600.0


def test_restore_drops_entries_outside_the_window():
    time = FakeTime()
    book = ledger(limit=1.0, clock=time.clock)
    reservation = book.reserve(model="m", prompt_tokens=1_000_000, completion_tokens=0)
    book.settle(reservation)
    state = book.export_state()
    time.advance(4000)
    restored = BudgetLedger(limit_usd=1.0, prices=PriceTable({"m": (1.0, 2.0)}), clock=time.clock)
    restored.restore_state(state)
    assert restored.rolling_spent_usd() == 0.0
    assert restored.total_spent_usd() == pytest.approx(1.0)


def test_settle_restored_reservation_is_a_noop():
    time = FakeTime()
    book = ledger(clock=time.clock)
    reservation = book.reserve(model="m", prompt_tokens=1000, completion_tokens=0)
    state = book.export_state()
    restored = ledger(clock=time.clock)
    restored.restore_state(state)
    # The reservation is no longer inflight after restore; settling it must not
    # double-charge.
    before = restored.rolling_spent_usd()
    assert restored.settle(reservation) == 0.0
    assert restored.rolling_spent_usd() == pytest.approx(before)


def test_snapshot_shape():
    book = ledger()
    snapshot = book.snapshot()
    assert snapshot["limitUsd"] == 1.0
    assert snapshot["windowSeconds"] == 3600.0
    assert snapshot["attempts"] == 0
    assert snapshot["inflight"] == 0


# ---------------------------------------------------------------------------
# Inference limiter
# ---------------------------------------------------------------------------


def test_limiter_serialises_concurrency_one():
    import time as real_time

    limiter = InferenceLimiter(concurrency=1, rpm=60)
    limiter.acquire(real_time.monotonic() + 1)
    assert limiter.snapshot()["inUse"] == 1
    # Another acquisition cannot succeed until release; the real deadline fires.
    with pytest.raises(RateLimitError):
        limiter.acquire(real_time.monotonic() + 0.05)
    limiter.release()
    limiter.acquire(real_time.monotonic() + 1)
    assert limiter.snapshot()["inUse"] == 1
    limiter.release()


def test_limiter_enforces_rpm_window():
    time = FakeTime()
    limiter = InferenceLimiter(concurrency=2, rpm=2, clock=time.clock, sleep=time.sleep)
    limiter.acquire(time.clock() + 1)
    limiter.release()
    limiter.acquire(time.clock() + 1)
    limiter.release()
    assert limiter.snapshot()["windowCount"] == 2
    with pytest.raises(RateLimitError):
        limiter.acquire(time.clock() + 0.3)
    time.advance(61)
    limiter.acquire(time.clock() + 1)
    limiter.release()
    assert limiter.snapshot()["windowCount"] == 1


def test_limiter_deadline_already_elapsed():
    limiter = InferenceLimiter(concurrency=1, rpm=1)
    with pytest.raises(RateLimitError):
        limiter.acquire(-1)


def test_limiter_rejects_invalid_settings():
    with pytest.raises(ValueError):
        InferenceLimiter(rpm=0)
    with pytest.raises(ValueError):
        InferenceLimiter(concurrency=0)


def test_limiter_factory_defaults_to_two():
    limiter = create_limiter()
    assert limiter.concurrency == 2
    assert limiter.rpm == 60


def test_limiter_context_manager_releases():
    limiter = InferenceLimiter(concurrency=1, rpm=60)
    with limiter:
        assert limiter.snapshot()["inUse"] == 1
    assert limiter.snapshot()["inUse"] == 0
