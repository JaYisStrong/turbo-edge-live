from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from tests.conftest import T0, make_window
from turbo_edge_live.adverse import (
    adverse_move_fraction,
    is_adverse_move,
    is_quote_expired,
)
from turbo_edge_live.domain import OrderStatus, Side, Stage, Strategy
from turbo_edge_live.money import (
    MoneyError,
    as_decimal,
    floor_to_tick,
    format_price,
    format_usdc,
    is_on_tick,
    micro_to_usd,
    order_cost_micro,
    shares_to_micro,
    usd_to_micro,
)
from turbo_edge_live.orderbook import OrderBook, favored_side
from turbo_edge_live.session import PHT, now_utc_from_ms, session_state, to_pht
from turbo_edge_live.strategy import (
    StrategyInput,
    evaluate,
    evaluate_fair_value_maker,
    flat_strike_filter,
)
from turbo_edge_live.volatility import (
    closes_to_sigma,
    compute_sigma_1m,
    compute_signal_metrics,
    log_returns,
    normal_cdf,
    sigma_remaining,
)


def test_money_conversions_and_formatting() -> None:
    assert as_decimal("1.25") == Decimal("1.25")
    assert usd_to_micro("1.2345675") == 1_234_568
    assert usd_to_micro("0.0000005") == 1
    assert micro_to_usd(2_500_000) == Decimal("2.5")
    assert format_usdc(0) == "$0.000000"
    assert format_usdc(1_234_567) == "$1.234567"
    assert format_usdc(-1_234_567) == "-$1.234567"
    assert order_cost_micro(5, Decimal("0.45")) == 2_250_000
    assert order_cost_micro(Decimal("2.5"), Decimal("0.5")) == 1_250_000
    assert shares_to_micro(Decimal("5")) == 5_000_000
    assert format_price(Decimal("0.4500")) == "0.45"
    assert format_price(Decimal("1.0")) == "1.0"
    assert format_price(Decimal("0.0025")) == "0.0025"


def test_money_rejects_bad_values() -> None:
    with pytest.raises(MoneyError):
        as_decimal("not-a-number")
    with pytest.raises(MoneyError):
        as_decimal("NaN")
    with pytest.raises(MoneyError):
        order_cost_micro(0, Decimal("0.5"))
    with pytest.raises(MoneyError):
        order_cost_micro(5, Decimal("1.2"))
    with pytest.raises(MoneyError):
        shares_to_micro(-1)
    with pytest.raises(MoneyError):
        floor_to_tick("0.5", "0")
    with pytest.raises(MoneyError):
        floor_to_tick("-0.1", "0.01")


@pytest.mark.parametrize(
    ("price", "tick", "expected"),
    [
        ("0.5999", "0.0025", Decimal("0.5975")),
        ("0.45", "0.01", Decimal("0.45")),
        ("0.459", "0.01", Decimal("0.45")),
        ("0.1999", "0.1", Decimal("0.1")),
        ("0.0009", "0.0001", Decimal("0.0009")),
        ("0", "0.01", Decimal("0")),
    ],
)
def test_floor_to_tick_exact(price: str, tick: str, expected: Decimal) -> None:
    result = floor_to_tick(price, tick)
    assert result == expected
    assert is_on_tick(expected, Decimal(tick))


def test_is_on_tick_false_for_negatives() -> None:
    assert not is_on_tick(Decimal("0.45"), Decimal("0"))
    assert not is_on_tick(Decimal("-0.45"), Decimal("0.01"))
    assert not is_on_tick(Decimal("0.455"), Decimal("0.01"))


def test_adverse_selection_math() -> None:
    assert adverse_move_fraction(Side.UP, Decimal("100"), Decimal("99")) == Decimal("0.01")
    assert adverse_move_fraction(Side.UP, Decimal("100"), Decimal("101")) == Decimal("-0.01")
    assert adverse_move_fraction(Side.DOWN, Decimal("100"), Decimal("101")) == Decimal("0.01")
    assert adverse_move_fraction(Side.DOWN, Decimal("100"), Decimal("99")) == Decimal("-0.01")
    assert is_adverse_move(Side.UP, Decimal("100"), Decimal("99.95"))
    assert not is_adverse_move(Side.UP, Decimal("100"), Decimal("99.98"))
    assert is_adverse_move(Side.DOWN, Decimal("100"), Decimal("100.05"))
    assert not is_adverse_move(Side.UP, None, Decimal("99"))
    assert not is_adverse_move(Side.UP, Decimal("0"), Decimal("99"))
    with pytest.raises(ValueError):
        adverse_move_fraction(Side.UP, Decimal("0"), Decimal("100"))
    assert is_quote_expired(1000, 13_000)
    assert not is_quote_expired(1000, 6_999)


def test_session_pht_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TURBO_EDGE_SESSION_GUARD", raising=False)

    def state_at(day: int, hour: int, minute: int, second: int = 0):
        dt = datetime(2026, 1, day, hour, minute, second, tzinfo=PHT)
        return session_state(dt.astimezone(UTC))

    midnight = state_at(1, 0, 0)
    assert not midnight.in_blackout and midnight.entries_allowed and not midnight.cancel_all_due
    just_before = state_at(1, 5, 29, 59)
    assert not just_before.in_blackout and just_before.entries_allowed
    allowed = state_at(1, 5, 30)
    assert allowed.entries_allowed and not allowed.in_blackout and allowed.reason is None
    day = state_at(1, 12, 0)
    assert day.entries_allowed and day.pht_date == "2026-01-01"
    assert day.minute_key == "2026-01-01T12:00"
    winddown = state_at(1, 23, 59)
    assert not winddown.in_wind_down and not winddown.cancel_all_due and winddown.entries_allowed
    assert state_at(1, 23, 58).entries_allowed
    # naive datetime treated as UTC and int accepted as epoch ms
    naive = datetime(2025, 12, 31, 21, 30, tzinfo=UTC).replace(tzinfo=None)
    assert session_state(naive).entries_allowed
    ms = int(allowed.now_pht.timestamp() * 1000)
    assert session_state(ms).entries_allowed
    assert to_pht(datetime(2026, 1, 1, 0, 0, tzinfo=UTC)).hour == 8
    assert now_utc_from_ms(0).tzinfo == UTC

    monkeypatch.setenv("TURBO_EDGE_SESSION_GUARD", "1")
    for hour, minute in ((0, 0), (5, 29), (5, 30), (12, 0), (23, 58), (23, 59)):
        state = state_at(1, hour, minute)
        assert not state.in_blackout
        assert not state.in_wind_down
        assert not state.cancel_all_due
        assert state.entries_allowed
        assert state.reason is None


def test_orderbook_operations() -> None:
    book = OrderBook()
    book.set_snapshot([(Decimal("0.45"), 10), (Decimal("0.44"), 0)], [(Decimal("0.50"), 5)])
    assert book.best_bid() == Decimal("0.45")
    assert book.best_ask() == Decimal("0.50")
    assert book.spread() == Decimal("0.05")
    assert book.mid() == Decimal("0.475")
    assert book.is_two_sided()
    assert book.best_bid() is not None
    book.set_level("bid", Decimal("0.46"), 3)
    assert book.best_bid() == Decimal("0.46")
    book.set_level("bid", Decimal("0.46"), 0)
    assert book.best_bid() == Decimal("0.45")
    book.set_level("ask", Decimal("0.49"), 2)
    assert book.best_ask() == Decimal("0.49")
    book.set_level("ask", Decimal("0.49"), 0)
    book.clear()
    assert not book.is_two_sided()
    assert book.spread() is None and book.mid() is None


def test_favored_side() -> None:
    up, down = OrderBook(), OrderBook()
    up.asks[Decimal("0.55")] = 1
    down.asks[Decimal("0.45")] = 1
    assert favored_side(up, down) == (Side.UP, Decimal("0.55"))
    assert favored_side(up, down)[0] is Side.UP
    up.asks[Decimal("0.45")] = 1
    assert favored_side(up, down) is None
    empty = OrderBook()
    assert favored_side(empty, down) is None


def test_volatility_functions() -> None:
    closes = [100.0 * (1.001 ** i) for i in range(32)]
    returns = log_returns(closes)
    assert len(returns) == 31
    assert log_returns([0.0, 1.0]) == []
    assert compute_sigma_1m(returns[:10]) is None
    sigma = compute_sigma_1m(returns)
    assert sigma is not None and sigma > 0
    assert compute_sigma_1m([float("nan")] * 30) is None
    assert sigma_remaining(sigma, 300) == pytest.approx(sigma * 1.05 * math.sqrt(5))
    assert sigma_remaining(None, 300) is None
    assert sigma_remaining(sigma, 0) is None
    assert sigma_remaining(-1, 300) is None
    assert normal_cdf(0) == 0.5
    metrics = compute_signal_metrics(1.01, 0.02)
    assert metrics["x"] == pytest.approx(math.log(1.01))
    assert 0 < metrics["p_model"] < 1
    assert closes_to_sigma(closes) == pytest.approx(sigma)


def _plan_inputs() -> StrategyInput:
    window = make_window()
    up, down = OrderBook(), OrderBook()
    up.set_snapshot([(Decimal("0.54"), 10)], [(Decimal("0.60"), 10)])
    down.set_snapshot([(Decimal("0.30"), 10)], [(Decimal("0.40"), 10)])
    return StrategyInput(
        asset="DOGE",
        window=window,
        now_ms=window.t_start_ms + 60_000,
        spot_mid=Decimal("100"),
        s0=Decimal("99.1"),
        books={Side.UP: up, Side.DOWN: down},
        sigma_1m=0.005,
        ticks={Side.UP: Decimal("0.01"), Side.DOWN: Decimal("0.01")},
    )


def test_strategy_emits_valid_order_plan() -> None:
    inp = _plan_inputs()
    plan = evaluate_fair_value_maker(inp)
    assert plan is not None
    assert plan.strategy is Strategy.FAIR_VALUE_MAKER
    assert plan.stage is Stage.STAGE_EARLY
    assert plan.side is Side.UP
    assert plan.limit_price == Decimal("0.56")
    assert plan.shares == 5
    assert plan.snapshot["pace_boost"] is False
    assert float(plan.snapshot["edge"]) >= 0.07
    assert evaluate(inp) == plan


def test_flat_strike_filter_boundary() -> None:
    assert flat_strike_filter(Decimal("100.07"), Decimal("100"))
    assert not flat_strike_filter(Decimal("100.12"), Decimal("100"))
    assert not flat_strike_filter(Decimal("99.88"), Decimal("100"))
    assert flat_strike_filter(Decimal("0"), Decimal("100"))
    assert flat_strike_filter(Decimal("100"), Decimal("0"))
    assert flat_strike_filter(Decimal("nan"), Decimal("100"))


@pytest.mark.parametrize(
    "overrides",
    [
        {"asset": "ETH"},
        {"now_ms": T0 * 1000 + 14_999},
        {"now_ms": T0 * 1000 + 450_001},
        {"spot_mid": Decimal("99.15")},
        {"s0": Decimal("0")},
        {"spot_mid": Decimal("NaN")},
        {"sigma_1m": None},
        {"sigma_1m": 0.0},
        {"books": {}},
    ],
)
def test_strategy_rejects_failed_gates(overrides: dict) -> None:
    inp = replace(_plan_inputs(), **overrides)
    assert evaluate_fair_value_maker(inp) is None


def test_strategy_other_gate_rejections() -> None:
    base = _plan_inputs()
    # Equal asks -> no favored side
    base.books[Side.UP].asks = {Decimal("0.55"): 1}
    base.books[Side.DOWN].asks = {Decimal("0.55"): 1}
    assert evaluate_fair_value_maker(base) is None

    inp = _plan_inputs()
    inp.books[Side.UP].asks = {Decimal("0.80"): 1}
    assert evaluate_fair_value_maker(inp) is None

    # turbo-edge port: spread >= 0.01; wider spread improves to best_bid + 2*tick
    inp = _plan_inputs()
    inp.books[Side.UP].bids = {Decimal("0.58"): 1}
    inp.books[Side.UP].asks = {Decimal("0.59"): 1}
    assert evaluate_fair_value_maker(inp) is None

    inp = _plan_inputs()
    inp.books[Side.UP].bids = {Decimal("0.58"): 1}
    inp.books[Side.UP].asks = {Decimal("0.61"): 1}
    plan = evaluate_fair_value_maker(inp)
    assert plan is not None
    assert plan.limit_price == Decimal("0.59")

    inp = _plan_inputs()
    inp.books[Side.UP].bids = {}
    assert evaluate_fair_value_maker(inp) is None

    inp = replace(_plan_inputs(), ticks={Side.UP: Decimal("0")})
    assert evaluate_fair_value_maker(inp) is not None  # falls back to 0.01 default

    inp = replace(_plan_inputs(), spot_mid=Decimal("101"), sigma_1m=5.0)
    inp.books[Side.UP].bids = {Decimal("0.54"): 1}
    assert evaluate_fair_value_maker(inp) is None


def test_domain_enum_helpers() -> None:
    assert Side.UP.direction == 1
    assert Side.DOWN.direction == -1
    assert Side.UP.opposite is Side.DOWN
    window = make_window()
    assert window.t_start_ms == window.t_start * 1000
    assert window.t_end_ms == window.t_end * 1000
    assert window.token_for(Side.UP) == window.up_token_id
    assert window.side_for_token(window.down_token_id) is Side.DOWN
    assert window.side_for_token("other") is None
    assert set(OrderStatus)  # enum importable