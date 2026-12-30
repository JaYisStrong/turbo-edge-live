from __future__ import annotations

import asyncio
import json
import math
import sqlite3
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import (
    T0,
    FakeGamma,
    FakeGateway,
    FakeHeartbeat,
    make_attempt,
    make_preflight,
    make_settings,
    make_window,
)
from turbo_edge_live import cli
from turbo_edge_live import engine as engine_module
from turbo_edge_live.config import DEFAULT_WINDOW_LOCK_SHARES, load_settings
from turbo_edge_live.db import Database, strategy_from_signal_json
from turbo_edge_live.domain import (
    ALLOWED_ASSETS,
    BLACKOUT_ASSETS,
    OrderPlan,
    OrderStatus,
    Side,
    Stage,
    Strategy,
)
from turbo_edge_live.engine import TradingEngine
from turbo_edge_live.orderbook import OrderBook
from turbo_edge_live.strategy import (
    SHARES,
    StrategyInput,
    evaluate_window_lock,
    taker_fee_per_share,
)
from turbo_edge_live.volatility import normal_cdf, sigma_remaining

NOW_MS = (T0 + 60) * 1000
LOCK_MS = (T0 + 430) * 1000


def _make_lock_input(
    *,
    elapsed_ms: int = 430_000,
    z: float = 2.0,
    ask: str = "0.85",
    ask_size: int = 50,
    asset: str = "DOGE",
    sigma: float = 0.005,
    direction: str = "UP",
) -> StrategyInput:
    window = make_window(asset, T0)
    sigma_rem = sigma_remaining(sigma, (900_000 - elapsed_ms) / 1000.0)
    assert sigma_rem is not None
    move = abs(z) * sigma_rem
    if direction == "UP":
        spot = Decimal(str(100.0 * math.exp(move)))
        s0 = Decimal("100")
    else:
        spot = Decimal(str(100.0 * math.exp(-move)))
        s0 = Decimal("100")
    favored_ask = Decimal(ask)
    low_ask = Decimal("0.15")
    up_book = OrderBook()
    down_book = OrderBook()
    up_ask = favored_ask if direction == "UP" else low_ask
    down_ask = favored_ask if direction == "DOWN" else low_ask
    up_size = ask_size if direction == "UP" else 10
    down_size = ask_size if direction == "DOWN" else 10
    up_book.set_snapshot(
        [(favored_ask - Decimal("0.05"), 10)],
        [(up_ask, up_size)],
    )
    down_book.set_snapshot(
        [(low_ask - Decimal("0.01"), 10)],
        [(down_ask, down_size)],
    )
    return StrategyInput(
        asset=asset,
        window=window,
        now_ms=window.t_start_ms + elapsed_ms,
        spot_mid=spot,
        s0=s0,
        books={Side.UP: up_book, Side.DOWN: down_book},
        sigma_1m=sigma,
        ticks={Side.UP: Decimal("0.01"), Side.DOWN: Decimal("0.01")},
    )


def test_evaluate_window_lock_happy_path_snapshot() -> None:
    plan = evaluate_window_lock(_make_lock_input(elapsed_ms=430_000, z=2.0, ask="0.85"))
    assert plan is not None
    assert plan.strategy is Strategy.WINDOW_LOCK
    assert plan.stage is Stage.STAGE_LOCK
    assert plan.side is Side.UP
    assert plan.limit_price == Decimal("0.85")
    assert plan.shares == DEFAULT_WINDOW_LOCK_SHARES == 10
    snap = plan.snapshot
    assert snap["shares"] == 10
    assert Decimal(str(snap["min_z"])) == Decimal("1.10")
    assert snap["strategy"] == "window_lock"
    assert snap["stage"] == "stage_lock"
    assert snap["favored_ask"] == "0.85"
    assert snap["elapsed_ms"] == 430_000
    assert float(snap["z"]) >= 0.9
    assert 0 < float(snap["p_model"]) < 1
    assert Decimal(str(snap["net_edge"])) > 0
    assert snap["post_only"] is False


@pytest.mark.parametrize(
    ("elapsed_ms", "expected"),
    [
        (359_999, False),
        (360_000, True),
        (599_999, True),
        (600_000, True),
        (855_000, True),
        (855_001, False),
        (870_000, False),
    ],
)
def test_evaluate_window_lock_time_gate(elapsed_ms: int, expected: bool) -> None:
    inp = _make_lock_input(elapsed_ms=elapsed_ms, z=3.0, ask="0.85")
    assert (evaluate_window_lock(inp) is not None) is expected


@pytest.mark.parametrize(
    ("elapsed_ms", "z", "expected"),
    [
        (430_000, 0.89, False),
        (430_000, 0.91, True),
        (599_999, 0.91, True),
        (600_000, 0.69, False),
        (600_000, 0.71, True),
        (855_000, 0.71, True),
        (855_000, 0.69, False),
    ],
)
def test_evaluate_window_lock_time_tiered_min_z(
    elapsed_ms: int, z: float, expected: bool
) -> None:
    inp = _make_lock_input(elapsed_ms=elapsed_ms, z=z, ask="0.80")
    assert (evaluate_window_lock(inp) is not None) is expected


@pytest.mark.parametrize(
    ("elapsed_ms", "ask", "z", "expected"),
    [
        (430_000, "0.84", 0.91, True),
        (430_000, "0.85", 1.09, False),
        (430_000, "0.85", 1.11, True),
        (700_000, "0.84", 0.71, True),
        (700_000, "0.85", 1.09, False),
        (700_000, "0.85", 1.11, True),
    ],
)
def test_evaluate_window_lock_high_ask_z_guard(
    elapsed_ms: int, ask: str, z: float, expected: bool
) -> None:
    inp = _make_lock_input(elapsed_ms=elapsed_ms, z=z, ask=ask)
    assert (evaluate_window_lock(inp) is not None) is expected


@pytest.mark.parametrize(
    ("ask", "expected"),
    [("0.71", False), ("0.72", True), ("0.86", True), ("0.87", False)],
)
def test_evaluate_window_lock_ask_band(ask: str, expected: bool) -> None:
    inp = _make_lock_input(elapsed_ms=420_000, z=4.0, ask=ask)
    assert (evaluate_window_lock(inp) is not None) is expected


def test_evaluate_window_lock_max_ask_override() -> None:
    inp = _make_lock_input(elapsed_ms=420_000, z=4.0, ask="0.87")
    assert evaluate_window_lock(inp, max_ask=Decimal("0.86")) is None
    assert evaluate_window_lock(inp, max_ask=Decimal("0.87")) is not None


def test_evaluate_window_lock_accepts_negative_post_fee_ev() -> None:
    inp = _make_lock_input(elapsed_ms=430_000, z=0.955, ask="0.83")
    p_model = Decimal(str(normal_cdf(0.955)))
    fee = taker_fee_per_share(DEFAULT_WINDOW_LOCK_SHARES, Decimal("0.83"), "DOGE")
    assert p_model - Decimal("0.83") > 0
    assert p_model - Decimal("0.83") - fee < 0
    plan = evaluate_window_lock(inp)
    assert plan is not None
    assert Decimal(str(plan.snapshot["net_edge"])) <= 0
    assert Decimal(str(plan.snapshot["taker_fee"])) == fee
    below_ask = evaluate_window_lock(
        _make_lock_input(elapsed_ms=430_000, z=0.91, ask="0.83")
    )
    assert below_ask is not None
    assert Decimal(str(below_ask.snapshot["net_edge"])) < 0
    good = evaluate_window_lock(_make_lock_input(elapsed_ms=430_000, z=1.2, ask="0.83"))
    assert good is not None
    assert Decimal(str(good.snapshot["net_edge"])) > 0


def test_window_lock_preflight_accepts_negative_post_fee_ev(
    tmp_path: Path, db: Database
) -> None:
    async def run() -> None:
        engine = TradingEngine(
            db,
            FakeGateway(),
            make_settings(tmp_path),
            gamma=FakeGamma(),
            heartbeat=FakeHeartbeat(),
            clock_ms=lambda: LOCK_MS,
        )
        plan = evaluate_window_lock(
            _make_lock_input(elapsed_ms=430_000, z=0.955, ask="0.83")
        )
        assert plan is not None
        assert Decimal(str(plan.snapshot["net_edge"])) < 0
        limit = await engine._entry_price_after_preflight(
            plan, make_preflight("DOGE-UP-TOKEN", tick="0.01"), Decimal("0.83")
        )
        assert limit == Decimal("0.83")

    asyncio.run(run())


@pytest.mark.parametrize(("size", "expected"), [(9, False), (10, True)])
def test_evaluate_window_lock_top_level_size(size: int, expected: bool) -> None:
    inp = _make_lock_input(elapsed_ms=430_000, z=2.0, ask="0.85", ask_size=size)
    assert (evaluate_window_lock(inp) is not None) is expected


def test_asset_configuration_includes_btc_and_only_blacklists_eth() -> None:
    assert ALLOWED_ASSETS == ("BTC", "DOGE", "XRP", "SOL")
    assert BLACKOUT_ASSETS == ("ETH",)


def test_evaluate_window_lock_btc_uses_five_percent_taker_fee() -> None:
    btc_input = _make_lock_input(asset="BTC", elapsed_ms=430_000, z=2.0, ask="0.85")
    doge_input = _make_lock_input(asset="DOGE", elapsed_ms=430_000, z=2.0, ask="0.85")
    btc_plan = evaluate_window_lock(btc_input)
    doge_plan = evaluate_window_lock(doge_input)
    assert btc_plan is not None
    assert doge_plan is not None
    btc_fee = taker_fee_per_share(DEFAULT_WINDOW_LOCK_SHARES, Decimal("0.85"), "BTC")
    doge_fee = taker_fee_per_share(DEFAULT_WINDOW_LOCK_SHARES, Decimal("0.85"), "DOGE")
    assert btc_fee == Decimal("0.006375")
    assert doge_fee == Decimal("0.001275")
    assert btc_fee == doge_fee * 5
    assert btc_plan.snapshot["asset"] == "BTC"
    assert Decimal(str(btc_plan.snapshot["taker_fee"])) == btc_fee
    assert Decimal(str(doge_plan.snapshot["taker_fee"])) == doge_fee
    assert Decimal(str(btc_plan.snapshot["net_edge"])) < Decimal(
        str(doge_plan.snapshot["net_edge"])
    )


def test_evaluate_window_lock_asset_and_direction_gates() -> None:
    assert evaluate_window_lock(_make_lock_input(asset="ETH", z=2.0)) is None
    inp = _make_lock_input(elapsed_ms=430_000, z=2.0, direction="UP")
    inp.books[Side.UP].asks = {Decimal("0.85"): 50}
    inp.books[Side.DOWN].asks = {Decimal("0.86"): 50}
    assert evaluate_window_lock(inp) is None
    down_plan = evaluate_window_lock(
        _make_lock_input(elapsed_ms=430_000, z=2.0, direction="DOWN")
    )
    assert down_plan is not None and down_plan.side is Side.DOWN


def test_window_lock_settings_defaults_and_env_overrides() -> None:
    defaults = load_settings(env={}, require_credentials=False)
    assert defaults.window_lock_max_ask == Decimal("0.86")
    assert defaults.window_lock_max_concurrent == 2
    assert defaults.window_lock_shares == DEFAULT_WINDOW_LOCK_SHARES == 10
    assert defaults.fvm_enabled is False
    overridden = load_settings(
        env={
            "WINDOW_LOCK_MAX_ASK": "0.85",
            "WINDOW_LOCK_MAX_CONCURRENT": "3",
            "WINDOW_LOCK_SHARES": "12",
            "FVM_ENABLED": "true",
        },
        require_credentials=False,
    )
    assert overridden.window_lock_max_ask == Decimal("0.85")
    assert overridden.window_lock_max_concurrent == 3
    assert overridden.window_lock_shares == 12
    assert overridden.fvm_enabled is True


def test_strategy_breakers_three_losses_and_win_reset(db: Database) -> None:
    assert db.get_strategy_breaker("window_lock") is None
    first = db.record_strategy_outcome("window_lock", won=False, now_ms=1)
    assert (first["consecutive_losses"], first["halted"], first["halt_reason"]) == (1, 0, None)
    win = db.record_strategy_outcome("window_lock", won=True, now_ms=2)
    assert (win["consecutive_losses"], win["halted"]) == (0, 0)
    db.record_strategy_outcome("window_lock", won=False, now_ms=3)
    second = db.record_strategy_outcome("window_lock", won=False, now_ms=4)
    assert (second["consecutive_losses"], second["halted"]) == (2, 0)
    halted = db.record_strategy_outcome("window_lock", won=False, now_ms=5)
    assert halted["consecutive_losses"] == 3
    assert halted["halted"] == 1
    assert halted["halt_reason"] == "3_consecutive_losses"
    assert db.get_strategy_breaker("fair_value_maker") is None
    fvm = db.record_strategy_outcome("fair_value_maker", won=False, now_ms=6)
    assert fvm["halted"] == 0


def _events_of_kind(db: Database, kind: str) -> list[dict[str, Any]]:
    return [event for event in db.recent_events(limit=200) if event["kind"] == kind]


def test_settlement_breaker_halts_without_killswitch_and_no_double_count(
    tmp_path: Path, db: Database
) -> None:
    async def run() -> None:
        gw = FakeGateway()
        engine = TradingEngine(
            db,
            gw,
            make_settings(tmp_path),
            gamma=FakeGamma(),
            heartbeat=FakeHeartbeat(),
            clock_ms=lambda: NOW_MS,
        )

        def seed_trade(asset: str, offset: int, signal_json: str, strategy: str) -> Any:
            window = make_window(
                asset,
                T0 - 1800 + offset,
                up_token=f"{asset}-UP-{offset}",
                down_token=f"{asset}-DOWN-{offset}",
                condition_id=f"0x{offset:064x}",
            )
            engine.register_window(window, NOW_MS)
            db.insert_order(
                order_id=f"ord-{asset}-{offset}",
                client_order_id=f"client-{asset}-{offset}",
                exchange_order_id=f"ord-{asset}-{offset}",
                window_id=window.window_id,
                asset=asset,
                token_id=window.up_token_id,
                side=Side.UP,
                limit_price=Decimal("0.85"),
                shares=5,
                status=OrderStatus.FILLED,
                placed_ts_ms=NOW_MS,
                entry_spot_mid=Decimal("100"),
                signal_json=signal_json,
                now_ms=NOW_MS,
                strategy=strategy,
                stage="stage_lock" if strategy == "window_lock" else "stage_early",
            )
            db.add_position_fill(
                window_id=window.window_id,
                asset=asset,
                token_id=window.up_token_id,
                side=Side.UP,
                shares=Decimal("5"),
                cost_micro=4_250_000,
                ts_ms=NOW_MS,
            )
            return window

        w1 = seed_trade("DOGE", 1, '{"strategy":"window_lock"}', "window_lock")
        settled1 = await engine.settle_window(w1, Side.DOWN, NOW_MS + 1000)
        assert settled1 is not None and settled1.payout_micro == 0
        breaker = db.get_strategy_breaker("window_lock")
        assert breaker is not None
        assert (breaker["consecutive_losses"], breaker["halted"]) == (1, 0)
        assert _events_of_kind(db, "strategy_halted") == []
        risk = db.get_risk_state()
        assert risk is not None and not risk.killswitch_latched

        retry = await engine.settle_window(w1, Side.DOWN, NOW_MS + 2000)
        assert retry is not None and retry.id == settled1.id
        assert db.get_strategy_breaker("window_lock")["consecutive_losses"] == 1

        w2 = seed_trade("XRP", 2, '{"strategy":"window_lock","stage":"stage_lock"}', "window_lock")
        settled2 = await engine.settle_window(w2, Side.DOWN, NOW_MS + 3000)
        assert settled2 is not None and settled2.payout_micro == 0
        breaker = db.get_strategy_breaker("window_lock")
        assert breaker is not None
        assert (breaker["consecutive_losses"], breaker["halted"]) == (2, 0)
        assert breaker["halt_reason"] is None
        assert _events_of_kind(db, "strategy_halted") == []
        risk = db.get_risk_state()
        assert risk is not None and not risk.killswitch_latched

        w3 = seed_trade(
            "SOL", 3, '{"strategy":"window_lock","stage":"stage_lock"}', "window_lock"
        )
        settled3 = await engine.settle_window(w3, Side.DOWN, NOW_MS + 5000)
        assert settled3 is not None and settled3.payout_micro == 0
        breaker = db.get_strategy_breaker("window_lock")
        assert breaker is not None
        assert (breaker["consecutive_losses"], breaker["halted"]) == (3, 1)
        assert breaker["halt_reason"] == "3_consecutive_losses"
        halted_events = _events_of_kind(db, "strategy_halted")
        assert len(halted_events) == 1
        assert halted_events[0]["payload"]["strategy"] == "window_lock"
        assert halted_events[0]["payload"]["halt_reason"] == "3_consecutive_losses"
        risk = db.get_risk_state()
        assert risk is not None and not risk.killswitch_latched

        await engine.settle_window(w3, Side.DOWN, NOW_MS + 6000)
        assert db.get_strategy_breaker("window_lock")["consecutive_losses"] == 3
        assert len(_events_of_kind(db, "strategy_halted")) == 1

        w4 = seed_trade("DOGE", 4, "{}", "fair_value_maker")
        await engine.settle_window(w4, Side.DOWN, NOW_MS + 7000)
        fvm = db.get_strategy_breaker("fair_value_maker")
        assert fvm is not None
        assert (fvm["consecutive_losses"], fvm["halted"]) == (1, 0)
        assert db.get_strategy_breaker("window_lock")["halted"] == 1

    asyncio.run(run())


def _prime_lock_asset(
    engine: TradingEngine,
    asset: str,
    now_ms: int,
    *,
    up_ask: str = "0.85",
    up_size: int = 50,
    up_bid: str = "0.80",
) -> None:
    window = make_window(asset, T0)
    window.open_strike = Decimal("100")
    stored = engine.register_window(window, now_ms)
    engine.on_book(
        stored.up_token_id,
        [(Decimal(up_bid), 50)],
        [(Decimal(up_ask), up_size)],
        now_ms,
    )
    engine.on_book(
        stored.down_token_id,
        [(Decimal("0.10"), 50)],
        [(Decimal("0.20"), 50)],
        now_ms,
    )
    engine.on_spot(asset, now_ms, Decimal("102.99"), Decimal("103.01"))
    engine.sigma_1m = lambda _asset: 0.005  # type: ignore[method-assign]


def _fake_fvm_plan() -> OrderPlan:
    return OrderPlan(
        strategy=Strategy.FAIR_VALUE_MAKER,
        stage=Stage.STAGE_EARLY,
        side=Side.UP,
        limit_price=Decimal("0.85"),
        shares=SHARES,
        snapshot={
            "strategy": Strategy.FAIR_VALUE_MAKER.value,
            "stage": Stage.STAGE_EARLY.value,
            "p_model": 0.99,
            "favored_ask": "0.86",
            "edge": "0.14",
        },
    )


def test_place_entries_blocks_same_window_double_up(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        gw = FakeGateway()
        engine = TradingEngine(
            db,
            gw,
            make_settings(tmp_path),
            gamma=FakeGamma(),
            heartbeat=FakeHeartbeat(),
            clock_ms=lambda: LOCK_MS,
        )
        window = make_window("DOGE", T0)
        engine.register_window(window, NOW_MS)
        db.insert_order(
            order_id="fvm-old",
            client_order_id="client-fvm-old",
            exchange_order_id="fvm-old",
            window_id=window.window_id,
            asset="DOGE",
            token_id=window.up_token_id,
            side=Side.UP,
            limit_price=Decimal("0.55"),
            shares=5,
            status=OrderStatus.FILLED,
            placed_ts_ms=NOW_MS,
            entry_spot_mid=Decimal("100"),
            signal_json='{"strategy":"fair_value_maker"}',
            now_ms=NOW_MS,
        )
        db.add_position_fill(
            window_id=window.window_id,
            asset="DOGE",
            token_id=window.up_token_id,
            side=Side.UP,
            shares=Decimal("5"),
            cost_micro=2_750_000,
            ts_ms=NOW_MS,
        )
        pos = db.active_positions_for_window(window.window_id)[0]
        db.close_positions_for_window(window.window_id, {pos.id: 0}, NOW_MS + 1)
        _prime_lock_asset(engine, "DOGE", LOCK_MS)
        assert await engine.place_entries(LOCK_MS) == 0
        assert gw.place_calls == []

        db.conn.execute("DELETE FROM positions WHERE window_id = ?", (window.window_id,))
        db.conn.execute("DELETE FROM orders WHERE window_id = ?", (window.window_id,))
        db.conn.commit()
        assert await engine.place_entries(LOCK_MS) == 1
        assert len(gw.place_calls) == 1
        call = gw.place_calls[0]
        assert call["post_only"] is False
        assert call["price"] == Decimal("0.85")
        assert call["shares"] == 10
        assert call["token_id"] == "DOGE-UP-TOKEN"
        rec = db.get_order("ord-1")
        assert rec is not None
        assert rec.shares == 10
        assert json.loads(rec.signal_json)["strategy"] == "window_lock"

    asyncio.run(run())


def test_place_entries_blocks_fvm_after_lock_trade_in_same_window(
    tmp_path: Path, db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        gw = FakeGateway()
        engine = TradingEngine(
            db,
            gw,
            make_settings(tmp_path, fvm_enabled=True),
            gamma=FakeGamma(),
            heartbeat=FakeHeartbeat(),
            clock_ms=lambda: NOW_MS,
        )
        window = make_window("DOGE", T0)
        window.open_strike = Decimal("100")
        stored = engine.register_window(window, NOW_MS)
        engine.on_book(
            stored.up_token_id,
            [(Decimal("0.80"), 50)],
            [(Decimal("0.85"), 50)],
            NOW_MS,
        )
        engine.on_book(
            stored.down_token_id,
            [(Decimal("0.10"), 50)],
            [(Decimal("0.20"), 50)],
            NOW_MS,
        )
        engine.on_spot("DOGE", NOW_MS, Decimal("102.99"), Decimal("103.01"))
        engine.sigma_1m = lambda _asset: 0.005  # type: ignore[method-assign]
        db.insert_order(
            order_id="lock-old",
            client_order_id="client-lock-old",
            exchange_order_id="lock-old",
            window_id=window.window_id,
            asset="DOGE",
            token_id=window.up_token_id,
            side=Side.UP,
            limit_price=Decimal("0.85"),
            shares=5,
            status=OrderStatus.FILLED,
            placed_ts_ms=NOW_MS,
            entry_spot_mid=Decimal("103"),
            signal_json='{"strategy":"window_lock"}',
            now_ms=NOW_MS,
            strategy="window_lock",
            stage="stage_lock",
        )
        db.add_position_fill(
            window_id=window.window_id,
            asset="DOGE",
            token_id=window.up_token_id,
            side=Side.UP,
            shares=Decimal("5"),
            cost_micro=4_250_000,
            ts_ms=NOW_MS,
        )
        pos = db.active_positions_for_window(window.window_id)[0]
        db.close_positions_for_window(window.window_id, {pos.id: 0}, NOW_MS + 1)
        monkeypatch.setattr(
            engine_module, "evaluate_fair_value_maker", lambda _inp: _fake_fvm_plan()
        )
        assert await engine.place_entries(NOW_MS) == 0
        assert gw.place_calls == []
        db.conn.execute("DELETE FROM positions WHERE window_id = ?", (window.window_id,))
        db.conn.execute("DELETE FROM orders WHERE window_id = ?", (window.window_id,))
        db.conn.commit()
        assert await engine.place_entries(NOW_MS) == 1

    asyncio.run(run())


def test_place_entries_enforces_window_lock_max_concurrent(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        gw = FakeGateway()
        settings = make_settings(tmp_path, window_lock_max_concurrent=1)
        engine = TradingEngine(
            db,
            gw,
            settings,
            gamma=FakeGamma(),
            heartbeat=FakeHeartbeat(),
            clock_ms=lambda: LOCK_MS,
        )
        for asset in ALLOWED_ASSETS:
            _prime_lock_asset(engine, asset, LOCK_MS)
        assert await engine.place_entries(LOCK_MS) == 1
        assert len(gw.place_calls) == 1
        call = gw.place_calls[0]
        assert call["token_id"] == "BTC-UP-TOKEN"
        assert call["post_only"] is False
        assert call["price"] == Decimal("0.85")
        assert call["shares"] == 10
        assert db.count_open_window_lock() == 1
        rec = db.get_order("ord-1")
        assert rec is not None
        assert rec.shares == 10
        assert json.loads(rec.signal_json)["strategy"] == "window_lock"
        assert await engine.place_entries(LOCK_MS) == 0
        assert len(gw.place_calls) == 1

    asyncio.run(run())


def test_place_entries_default_allows_two_window_locks(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        gw = FakeGateway()
        gw.attempts = [
            make_attempt(order_id="ord-1", client_order_id="client-1"),
            make_attempt(order_id="ord-2", client_order_id="client-2"),
        ]
        engine = TradingEngine(
            db,
            gw,
            make_settings(tmp_path),
            gamma=FakeGamma(),
            heartbeat=FakeHeartbeat(),
            clock_ms=lambda: LOCK_MS,
        )
        for asset in ALLOWED_ASSETS:
            _prime_lock_asset(engine, asset, LOCK_MS)
        assert await engine.place_entries(LOCK_MS) == 2
        assert len(gw.place_calls) == 2
        assert [call["shares"] for call in gw.place_calls] == [10, 10]
        assert db.count_open_window_lock() == 2

    asyncio.run(run())


def test_halted_window_lock_skipped_while_fvm_trades(
    tmp_path: Path, db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        for _ in range(3):
            db.record_strategy_outcome("window_lock", won=False, now_ms=NOW_MS)
        gw = FakeGateway()
        engine = TradingEngine(
            db,
            gw,
            make_settings(tmp_path, fvm_enabled=True),
            gamma=FakeGamma(),
            heartbeat=FakeHeartbeat(),
            clock_ms=lambda: LOCK_MS,
        )
        _prime_lock_asset(engine, "DOGE", LOCK_MS)
        assert await engine.place_entries(LOCK_MS) == 0
        assert gw.place_calls == []
        monkeypatch.setattr(
            engine_module, "evaluate_fair_value_maker", lambda _inp: _fake_fvm_plan()
        )
        assert await engine.place_entries(LOCK_MS) == 1
        assert len(gw.place_calls) == 1
        assert gw.place_calls[0]["price"] == Decimal("0.85")
        rec = db.get_order("ord-1")
        assert rec is not None
        assert json.loads(rec.signal_json)["strategy"] == "fair_value_maker"

    asyncio.run(run())


def test_cli_reset_breaker_and_report_strategy_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "cli.db"
    env_file = tmp_path / "test.env"
    env_file.write_text(f"TURBO_EDGE_LIVE_DB_PATH={db_path}\n", encoding="utf-8")
    db = Database(db_path)
    try:
        for strategy in ("fair_value_maker", "window_lock"):
            db.record_strategy_outcome(strategy, won=False, now_ms=1)
            db.record_strategy_outcome(strategy, won=False, now_ms=2)
            db.record_strategy_outcome(strategy, won=False, now_ms=3)
    finally:
        db.close()

    assert (
        cli.main(
            ["--env-file", str(env_file), "reset-breaker", "--strategy", "window_lock"]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["strategy"] == "window_lock"
    assert len(payload["reset"]) == 1
    assert payload["reset"][0]["halted"] == 0
    db = Database(db_path)
    try:
        wl = db.get_strategy_breaker("window_lock")
        assert wl is not None
        assert (wl["consecutive_losses"], wl["halted"], wl["halt_reason"]) == (0, 0, None)
        fvm = db.get_strategy_breaker("fair_value_maker")
        assert fvm is not None and fvm["halted"] == 1
    finally:
        db.close()

    assert cli.main(["--env-file", str(env_file), "report", "--json"]) == 0
    report_payload = json.loads(capsys.readouterr().out)
    breakers = {row["strategy"]: row for row in report_payload["strategy_breakers"]}
    assert breakers["window_lock"]["halted"] == 0
    assert breakers["fair_value_maker"]["halted"] == 1
    assert cli.main(["--env-file", str(env_file), "report"]) == 0
    text = capsys.readouterr().out
    assert "strategy breakers:" in text
    assert "fair_value_maker" in text and "halted=True" in text

    assert cli.main(["--env-file", str(env_file), "reset-breaker", "--strategy", "all"]) == 0
    capsys.readouterr()
    db = Database(db_path)
    try:
        assert db.get_strategy_breaker("window_lock")["halted"] == 0
        assert db.get_strategy_breaker("fair_value_maker")["halted"] == 0
    finally:
        db.close()


def test_strategy_from_signal_json_defaults_safely() -> None:
    assert strategy_from_signal_json('{"strategy":"window_lock"}') == "window_lock"
    assert strategy_from_signal_json("{}") == "fair_value_maker"
    assert strategy_from_signal_json("not-json") == "fair_value_maker"
    assert strategy_from_signal_json('{"strategy":"unknown"}') == "fair_value_maker"
    assert strategy_from_signal_json(None) == "fair_value_maker"


def test_legacy_orders_table_migrated_for_window_lock(tmp_path: Path) -> None:
    path = tmp_path / "legacy.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE orders (
            order_id TEXT PRIMARY KEY,
            client_order_id TEXT NOT NULL,
            exchange_order_id TEXT,
            window_id TEXT NOT NULL,
            asset TEXT NOT NULL,
            strategy TEXT NOT NULL CHECK (strategy = 'fair_value_maker'),
            stage TEXT NOT NULL CHECK (stage = 'stage_early'),
            token_id TEXT NOT NULL,
            side TEXT NOT NULL CHECK (side IN ('Up', 'Down')),
            limit_price TEXT NOT NULL,
            shares INTEGER NOT NULL CHECK (shares = 5),
            status TEXT NOT NULL,
            filled_shares TEXT NOT NULL DEFAULT '0',
            filled_cost_micro INTEGER NOT NULL DEFAULT 0,
            placed_ts_ms INTEGER NOT NULL,
            entry_spot_mid TEXT,
            signal_json TEXT NOT NULL DEFAULT '{}',
            cancel_reason TEXT,
            reject_reason TEXT,
            created_ts INTEGER NOT NULL,
            updated_ts INTEGER NOT NULL
        );
        CREATE INDEX idx_orders_status ON orders(status);
        CREATE INDEX idx_orders_window ON orders(window_id);
        """
    )
    conn.execute(
        """
        INSERT INTO orders(
            order_id, client_order_id, window_id, asset, strategy, stage, token_id,
            side, limit_price, shares, status, placed_ts_ms, created_ts, updated_ts
        ) VALUES ('legacy-1', 'client-1', 'w1', 'DOGE', 'fair_value_maker', 'stage_early',
                  'DOGE-UP-TOKEN', 'Up', '0.55', 5, 'FILLED', 1, 1, 1)
        """
    )
    conn.commit()
    conn.close()
    db = Database(path)
    try:
        db.insert_order(
            order_id="lock-1",
            client_order_id="client-2",
            exchange_order_id="lock-1",
            window_id="w2",
            asset="DOGE",
            token_id="DOGE-UP-TOKEN",
            side=Side.UP,
            limit_price=Decimal("0.85"),
            shares=10,
            status=OrderStatus.OPEN,
            placed_ts_ms=2,
            entry_spot_mid=Decimal("103"),
            signal_json='{"strategy":"window_lock"}',
            now_ms=2,
            strategy="window_lock",
            stage="stage_lock",
        )
        assert db.get_order("legacy-1") is not None
        lock_order = db.get_order("lock-1")
        assert lock_order is not None and lock_order.shares == 10
    finally:
        db.close()
