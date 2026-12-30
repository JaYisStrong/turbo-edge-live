from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path

from turbo_edge_live import engine as engine_module
from turbo_edge_live.db import Database
from turbo_edge_live.domain import OrderStatus, Side, Strategy
from turbo_edge_live.engine import TradingEngine
from turbo_edge_live.orderbook import OrderBook
from turbo_edge_live.session import SessionState
from turbo_edge_live.strategy import (
    FAIR_VALUE_MIN_EDGE,
    FAIR_VALUE_MIN_SPREAD,
    STAGE_EARLY_MS,
    SHARES,
    StrategyInput,
    evaluate_fair_value_maker,
    evaluate_window_lock,
)

from tests.conftest import (
    T0,
    FakeGateway,
    FakeGamma,
    FakeHeartbeat,
    make_settings,
    make_window,
)


def _fvm_input(*, elapsed_ms: int = 60_000) -> StrategyInput:
    window = make_window()
    up, down = OrderBook(), OrderBook()
    up.set_snapshot([(Decimal("0.53"), 20)], [(Decimal("0.60"), 20)])
    down.set_snapshot([(Decimal("0.37"), 20)], [(Decimal("0.40"), 20)])
    return StrategyInput(
        asset="DOGE",
        window=window,
        now_ms=window.t_start_ms + elapsed_ms,
        spot_mid=Decimal("100.30"),
        s0=Decimal("100.00"),
        books={Side.UP: up, Side.DOWN: down},
        sigma_1m=0.003,
        ticks={Side.UP: Decimal("0.01"), Side.DOWN: Decimal("0.01")},
    )


def test_fair_value_maker_ported_thresholds_and_maker_pricing() -> None:
    assert STAGE_EARLY_MS == (15_000, 450_000)
    assert FAIR_VALUE_MIN_EDGE == Decimal("0.025")
    assert FAIR_VALUE_MIN_SPREAD == Decimal("0.01")

    plan = evaluate_fair_value_maker(_fvm_input(elapsed_ms=60_000))
    assert plan is not None
    assert plan.strategy is Strategy.FAIR_VALUE_MAKER
    assert plan.side is Side.UP
    assert plan.limit_price == Decimal("0.55")  # spread >= 0.04: best_bid + 2*tick
    assert plan.shares == SHARES
    assert Decimal(str(plan.snapshot["min_edge"])) == Decimal("0.025")
    assert Decimal(str(plan.snapshot["spread"])) >= Decimal("0.01")

    # outside turbo-edge early window
    assert evaluate_fair_value_maker(_fvm_input(elapsed_ms=14_999)) is None
    assert evaluate_fair_value_maker(_fvm_input(elapsed_ms=450_001)) is None

    # narrower spread keeps best_bid + tick pricing
    narrow = _fvm_input()
    narrow.books[Side.UP].bids = {Decimal("0.55"): 20}
    narrow.books[Side.UP].asks = {Decimal("0.58"): 20}
    narrow_plan = evaluate_fair_value_maker(narrow)
    assert narrow_plan is not None
    assert narrow_plan.limit_price == Decimal("0.56")

    # spread below the 0.01 minimum is rejected
    inp = _fvm_input()
    inp.ticks[Side.UP] = Decimal("0.001")
    inp.books[Side.UP].bids = {Decimal("0.596"): 20}
    inp.books[Side.UP].asks = {Decimal("0.600"): 20}
    assert evaluate_fair_value_maker(inp) is None


def test_fvm_posts_post_only_and_window_lock_remains_taker(
    tmp_path: Path, db: Database, monkeypatch
) -> None:
    async def run() -> None:
        gw = FakeGateway()
        now_ms = T0 * 1000 + 60_000
        real_session_state = engine_module.session_state
        monkeypatch.setattr(
            engine_module,
            "session_state",
            lambda _now_ms: SessionState(
                now_pht=real_session_state(1_700_000_000_000).now_pht,
                in_blackout=False,
                in_wind_down=False,
                cancel_all_due=False,
                entries_allowed=True,
                reason=None,
            ),
        )
        engine = TradingEngine(
            db,
            gw,
            make_settings(tmp_path, fvm_enabled=True),
            gamma=FakeGamma(),
            heartbeat=FakeHeartbeat(),
            clock_ms=lambda: now_ms,
        )
        window = make_window()
        window.open_strike = Decimal("100.00")
        stored = engine.register_window(window, now_ms)
        engine.on_spot("DOGE", now_ms, Decimal("100.29"), Decimal("100.31"))
        engine.on_book(stored.up_token_id, [(Decimal("0.53"), 20)], [(Decimal("0.60"), 20)], now_ms)
        engine.on_book(stored.down_token_id, [(Decimal("0.37"), 20)], [(Decimal("0.40"), 20)], now_ms)
        engine.sigma_1m = lambda asset: 0.003  # type: ignore[method-assign]
        engine.last_risk_ok = True
        engine._startup_done = True
        engine.heartbeat = type("HB", (), {"is_healthy": lambda self, _now_ms: True})()

        placed = await engine.place_entries(now_ms)
        assert placed == 1
        assert gw.place_calls[0]["post_only"] is True
        assert gw.place_calls[0]["price"] == Decimal("0.55")
        open_orders = db.list_working_orders()
        assert len(open_orders) == 1
        assert open_orders[0].status is OrderStatus.OPEN

        # window_lock remains taker path
        up = OrderBook()
        down = OrderBook()
        up.set_snapshot([(Decimal("0.70"), 20)], [(Decimal("0.80"), 20)])
        down.set_snapshot([(Decimal("0.15"), 20)], [(Decimal("0.20"), 20)])
        lock_inp = StrategyInput(
            asset="DOGE",
            window=stored,
            now_ms=stored.t_start_ms + 430_000,
            spot_mid=Decimal("101.00"),
            s0=Decimal("100.00"),
            books={Side.UP: up, Side.DOWN: down},
            sigma_1m=0.003,
            ticks={Side.UP: Decimal("0.01"), Side.DOWN: Decimal("0.01")},
        )
        plan = evaluate_window_lock(lock_inp)
        assert plan is not None
        assert plan.shares == 10
        assert plan.snapshot.get("post_only") is False
        assert plan.snapshot.get("taker") is True

    asyncio.run(run())


def test_fvm_disabled_default_skips_evaluation_and_quoting(
    tmp_path: Path, db: Database, monkeypatch
) -> None:
    async def run() -> None:
        gw = FakeGateway()
        now_ms = T0 * 1000 + 60_000
        real_session_state = engine_module.session_state
        monkeypatch.setattr(
            engine_module,
            "session_state",
            lambda _now_ms: SessionState(
                now_pht=real_session_state(1_700_000_000_000).now_pht,
                in_blackout=False,
                in_wind_down=False,
                cancel_all_due=False,
                entries_allowed=True,
                reason=None,
            ),
        )
        settings = make_settings(tmp_path)
        assert settings.fvm_enabled is False
        engine = TradingEngine(
            db,
            gw,
            settings,
            gamma=FakeGamma(),
            heartbeat=FakeHeartbeat(),
            clock_ms=lambda: now_ms,
        )
        window = make_window()
        window.open_strike = Decimal("100.00")
        stored = engine.register_window(window, now_ms)
        engine.on_spot("DOGE", now_ms, Decimal("100.29"), Decimal("100.31"))
        engine.on_book(stored.up_token_id, [(Decimal("0.53"), 20)], [(Decimal("0.60"), 20)], now_ms)
        engine.on_book(stored.down_token_id, [(Decimal("0.37"), 20)], [(Decimal("0.40"), 20)], now_ms)
        engine.sigma_1m = lambda asset: 0.003  # type: ignore[method-assign]
        engine.last_risk_ok = True
        engine._startup_done = True
        engine.heartbeat = type("HB", (), {"is_healthy": lambda self, _now_ms: True})()
        monkeypatch.setattr(
            engine_module,
            "evaluate_fair_value_maker",
            lambda _inp: (_ for _ in ()).throw(AssertionError("FVM must stay disabled")),
        )
        assert await engine.place_entries(now_ms) == 0
        assert gw.place_calls == []

    asyncio.run(run())