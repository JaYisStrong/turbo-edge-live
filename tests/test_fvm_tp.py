from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from pathlib import Path

from tests.conftest import (
    T0,
    FakeGateway,
    FakeHeartbeat,
    make_open_order,
    make_settings,
    make_window,
)
from turbo_edge_live.config import (
    DEFAULT_FVM_TP_CUTOFF_REMAINING_MS,
    DEFAULT_FVM_TP_MAX_PRICE,
    DEFAULT_FVM_TP_RETURN_PCT,
    Settings,
    load_settings,
)
from turbo_edge_live.db import Database, is_fvm_tp_signal, strategy_from_signal_json
from turbo_edge_live.domain import OrderStatus, Side, Stage, Strategy
from turbo_edge_live.engine import ActiveQuote, TradingEngine, compute_fvm_tp_price

NOW_MS = (T0 + 60) * 1000


def _engine(
    tmp_path: Path,
    db: Database,
    *,
    settings: Settings | None = None,
) -> tuple[TradingEngine, FakeGateway]:
    gw = FakeGateway()
    engine = TradingEngine(
        db,
        gw,
        settings or make_settings(tmp_path),
        gamma=None,
        heartbeat=FakeHeartbeat(),
        clock_ms=lambda: NOW_MS,
    )
    return engine, gw


def _window(engine: TradingEngine, asset: str = "DOGE", now_ms: int = NOW_MS):
    window = make_window(asset, T0)
    existing = engine.db.get_window(window.window_id)
    return existing if existing is not None else engine.register_window(window, now_ms)


def _add_quote(
    engine: TradingEngine,
    db: Database,
    order_id: str,
    *,
    asset: str = "DOGE",
    strategy: Strategy = Strategy.FAIR_VALUE_MAKER,
    side: Side = Side.UP,
    price: str = "0.55",
    now_ms: int = NOW_MS,
) -> ActiveQuote:
    window = _window(engine, asset, now_ms)
    token_id = window.token_for(side)
    stage = (
        Stage.STAGE_EARLY
        if strategy is Strategy.FAIR_VALUE_MAKER
        else Stage.STAGE_LOCK
    )
    db.insert_order(
        order_id=order_id,
        client_order_id=f"client-{order_id}",
        exchange_order_id=order_id,
        window_id=window.window_id,
        asset=window.asset,
        token_id=token_id,
        side=side,
        limit_price=Decimal(price),
        shares=5,
        status=OrderStatus.OPEN,
        placed_ts_ms=now_ms,
        entry_spot_mid=Decimal("100"),
        signal_json=json.dumps({"strategy": strategy.value}),
        now_ms=now_ms,
        strategy=strategy.value,
        stage=stage.value,
    )
    quote = ActiveQuote(
        db_order_id=order_id,
        exchange_order_id=order_id,
        client_order_id=f"client-{order_id}",
        window_id=window.window_id,
        asset=window.asset,
        token_id=token_id,
        side=side,
        limit_price=Decimal(price),
        shares=5,
        placed_ts_ms=now_ms,
        entry_spot_mid=Decimal("100"),
        strategy=strategy,
        stage=stage,
    )
    engine.active_quotes[order_id] = quote
    return quote


def test_fvm_tp_pricing_math_defaults_and_env_config() -> None:
    defaults = Settings()
    assert defaults.fvm_tp_enabled is True
    assert defaults.fvm_tp_return_pct == DEFAULT_FVM_TP_RETURN_PCT == Decimal("0.35")
    assert defaults.fvm_tp_max_price == DEFAULT_FVM_TP_MAX_PRICE == Decimal("0.98")
    assert (
        defaults.fvm_tp_cutoff_remaining_ms
        == DEFAULT_FVM_TP_CUTOFF_REMAINING_MS
        == 30_000
    )

    tick = Decimal("0.01")
    assert compute_fvm_tp_price(Decimal("0.55"), tick) == Decimal("0.74")
    assert compute_fvm_tp_price(Decimal("0.60"), tick) == Decimal("0.81")
    assert compute_fvm_tp_price(Decimal("0.70"), tick) == Decimal("0.94")
    assert compute_fvm_tp_price(Decimal("0.99"), tick) < Decimal("1")

    loaded = load_settings(
        env={
            "FVM_TP_ENABLED": "false",
            "FVM_TP_RETURN_PCT": "0.25",
            "FVM_TP_MAX_PRICE": "0.95",
            "FVM_TP_CUTOFF_REMAINING_MS": "12000",
        },
        require_credentials=False,
    )
    assert loaded.fvm_tp_enabled is False
    assert loaded.fvm_tp_return_pct == Decimal("0.25")
    assert loaded.fvm_tp_max_price == Decimal("0.95")
    assert loaded.fvm_tp_cutoff_remaining_ms == 12_000


def test_fvm_fill_places_post_only_sell_only_for_fvm(
    tmp_path: Path, db: Database
) -> None:
    async def run() -> None:
        engine, gw = _engine(tmp_path, db)
        fvm_quote = _add_quote(engine, db, "fvm-buy", price="0.55")

        await engine._update_fill_from_cumulative(fvm_quote, Decimal("5"), NOW_MS)

        assert len(gw.sell_calls) == 1
        call = gw.sell_calls[0]
        assert call["post_only"] is True
        assert call["token_id"] == fvm_quote.token_id
        assert call["price"] == Decimal("0.74")
        assert Decimal(str(call["shares"])) == Decimal("5")
        assert call["best_bid"] is None

        tp_orders = [
            order
            for order in db.orders_for_window(fvm_quote.window_id)
            if is_fvm_tp_signal(order.signal_json)
        ]
        assert len(tp_orders) == 1
        tp_order = tp_orders[0]
        assert tp_order.side is Side.UP
        assert tp_order.limit_price == Decimal("0.74")
        assert tp_order.shares == 5
        assert tp_order.status is OrderStatus.OPEN
        assert strategy_from_signal_json(tp_order.signal_json) == "fair_value_maker"
        tp_payload = json.loads(tp_order.signal_json)
        assert tp_payload["action"] == "SELL"
        assert tp_payload["parent_order_id"] == "fvm-buy"

        placed_events = [
            event for event in db.recent_events() if event["kind"] == "fvm_tp_placed"
        ]
        assert len(placed_events) == 1
        assert placed_events[0]["payload"]["order_id"] == tp_order.order_id
        assert placed_events[0]["payload"]["tp_price"] == "0.74"

        lock_quote = _add_quote(
            engine,
            db,
            "lock-buy",
            asset="XRP",
            strategy=Strategy.WINDOW_LOCK,
            price="0.55",
        )
        sells_before = len(gw.sell_calls)
        await engine._update_fill_from_cumulative(lock_quote, Decimal("5"), NOW_MS)
        assert len(gw.sell_calls) == sells_before
        lock_tp_orders = [
            order
            for order in db.orders_for_window(lock_quote.window_id)
            if is_fvm_tp_signal(order.signal_json)
        ]
        assert lock_tp_orders == []

    asyncio.run(run())


def test_fvm_tp_cutoff_cancels_resting_sell_without_closing_position(
    tmp_path: Path, db: Database
) -> None:
    async def run() -> None:
        engine, gw = _engine(tmp_path, db)
        quote = _add_quote(engine, db, "fvm-cutoff", price="0.55")
        await engine._update_fill_from_cumulative(quote, Decimal("5"), NOW_MS)
        await engine._finalize_quote(quote, OrderStatus.FILLED, NOW_MS)

        tp_events = [
            event for event in db.recent_events() if event["kind"] == "fvm_tp_placed"
        ]
        tp_id = tp_events[0]["payload"]["order_id"]
        assert tp_id in engine.active_quotes
        assert engine.active_quotes[tp_id].is_tp_sell is True

        window = db.get_window(quote.window_id)
        assert window is not None
        cutoff_ms = int(engine.settings.fvm_tp_cutoff_remaining_ms)
        assert await engine.guard_open_quotes(window.t_end_ms - cutoff_ms - 1) == 0
        assert tp_id in engine.active_quotes

        assert await engine.guard_open_quotes(window.t_end_ms - cutoff_ms) == 1
        assert tp_id not in engine.active_quotes
        assert gw.cancel_calls == [[tp_id]]
        assert db.get_order(tp_id).status is OrderStatus.CANCELED
        assert any(
            event["kind"] == "fvm_tp_canceled"
            and event["payload"]["reason"] == "fvm_tp_cutoff"
            for event in db.recent_events()
        )
        active_positions = db.active_positions_for_window(quote.window_id)
        assert len(active_positions) == 1
        assert db.get_settlement_by_window(quote.window_id) is None

    asyncio.run(run())


def test_fvm_tp_fill_closes_position_records_pnl_and_updates_breaker(
    tmp_path: Path, db: Database
) -> None:
    async def run() -> None:
        engine, gw = _engine(tmp_path, db)
        db.record_strategy_outcome("fair_value_maker", won=False, now_ms=NOW_MS - 10)
        quote = _add_quote(engine, db, "fvm-pnl", price="0.55")
        await engine._update_fill_from_cumulative(quote, Decimal("5"), NOW_MS)
        await engine._finalize_quote(quote, OrderStatus.FILLED, NOW_MS)

        tp_events = [
            event for event in db.recent_events() if event["kind"] == "fvm_tp_placed"
        ]
        tp_id = tp_events[0]["payload"]["order_id"]
        tp_quote = engine.active_quotes[tp_id]
        assert gw.sell_calls[0]["price"] == Decimal("0.74")

        state = make_open_order(
            tp_id,
            token_id=quote.token_id,
            side="SELL",
            price="0.74",
            original="5",
            matched="5",
            status="MATCHED",
        )
        await engine._apply_order_state(tp_quote, state, NOW_MS + 1_000)

        assert db.active_positions() == []
        settlement = db.get_settlement_by_window(quote.window_id)
        assert settlement is not None
        assert settlement.payout_micro == 3_700_000
        assert settlement.cost_micro == 2_750_000
        assert settlement.realized_pnl_micro == 950_000
        assert settlement.redeemed_ts_ms is not None
        assert settlement.redeem_tx_hash == "fvm_tp_sell"
        assert db.pending_redemptions() == []

        tp_order = db.get_order(tp_id)
        assert tp_order is not None
        assert tp_order.status is OrderStatus.FILLED
        assert tp_order.filled_shares == Decimal("5")
        assert tp_order.filled_cost_micro == 3_700_000
        assert tp_id not in engine.active_quotes
        assert len(db.list_fills()) == 1

        breaker = db.get_strategy_breaker("fair_value_maker")
        assert breaker is not None
        assert breaker["consecutive_losses"] == 0
        filled_events = [
            event for event in db.recent_events() if event["kind"] == "fvm_tp_filled"
        ]
        assert len(filled_events) == 1
        payload = filled_events[0]["payload"]
        assert payload["order_id"] == tp_id
        assert payload["realized_pnl_micro"] == 950_000
        assert payload["buy_cost_micro"] == 2_750_000
        assert payload["proceeds_micro"] == 3_700_000
        assert payload["position_closed"] is True

    asyncio.run(run())


def test_fvm_tp_disabled_places_no_sell(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        engine, gw = _engine(
            tmp_path, db, settings=make_settings(tmp_path, fvm_tp_enabled=False)
        )
        quote = _add_quote(engine, db, "fvm-disabled", price="0.55")
        await engine._update_fill_from_cumulative(quote, Decimal("5"), NOW_MS)
        assert gw.sell_calls == []
        assert not any(
            is_fvm_tp_signal(order.signal_json)
            for order in db.orders_for_window(quote.window_id)
        )

    asyncio.run(run())
