from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import (
    T0,
    FakeGamma,
    FakeGateway,
    FakeHeartbeat,
    gamma_event_dict,
    make_attempt,
    make_open_order,
    make_preflight,
    make_settings,
    make_window,
)
from turbo_edge_live import engine as engine_module
from turbo_edge_live.config import Settings
from turbo_edge_live.db import Database
from turbo_edge_live.discovery import DiscoveryError, MalformedOutcomePrices
from turbo_edge_live.domain import OrderPlan, OrderStatus, Side, Stage, Strategy
from turbo_edge_live.engine import ActiveQuote, TradingEngine, current_window_id
from turbo_edge_live.gateway import (
    BalanceView,
    CancelResult,
    OrderValidationError,
    PositionView,
    Preflight,
    PreflightError,
)

NOW_MS = (T0 + 60) * 1000
_DEFAULT = object()


def _engine(
    tmp_path: Path,
    db: Database,
    *,
    gateway: Any = None,
    gamma: Any = _DEFAULT,
    heartbeat: Any = _DEFAULT,
    settings: Settings | None = None,
    **kwargs: Any,
) -> tuple[TradingEngine, FakeGateway, FakeHeartbeat, Any]:
    gw = gateway if gateway is not None else FakeGateway()
    hb = FakeHeartbeat() if heartbeat is _DEFAULT else heartbeat
    ga = FakeGamma() if gamma is _DEFAULT else gamma
    eng = TradingEngine(
        db,
        gw,
        settings or make_settings(tmp_path),
        gamma=ga,
        heartbeat=hb,
        clock_ms=lambda: NOW_MS,
        **kwargs,
    )
    return eng, gw, hb, ga


def _prime_doge(
    engine: TradingEngine,
    *,
    now_ms: int = NOW_MS,
    strike: Decimal | None = Decimal("99.1"),
    window: Any | None = None,
) -> Any:
    win = window or make_window("DOGE", T0)
    win.open_strike = strike
    stored = engine.register_window(win, now_ms)
    engine.on_book(
        stored.up_token_id,
        [(Decimal("0.54"), 50)],
        [(Decimal("0.60"), 50)],
        now_ms,
    )
    engine.on_book(
        stored.down_token_id,
        [(Decimal("0.30"), 50)],
        [(Decimal("0.40"), 50)],
        now_ms,
    )
    engine.on_spot("DOGE", now_ms, Decimal("99.9"), Decimal("100.1"))
    engine.sigma_1m = lambda asset: 0.005  # type: ignore[method-assign]
    return stored


def _add_quote(
    engine: TradingEngine,
    db: Database,
    order_id: str,
    *,
    window: Any | None = None,
    token_id: str | None = None,
    side: Side = Side.UP,
    price: str = "0.55",
    placed_ts_ms: int = NOW_MS,
    entry_spot_mid: str | None = "100",
    status: OrderStatus = OrderStatus.OPEN,
    unknown: bool = False,
    lookup_ids: tuple[str, ...] = (),
    client_order_id: str | None = None,
) -> ActiveQuote:
    win = window or db.get_window(f"doge-updown-15m-{T0}")
    if win is None:
        win = engine.register_window(make_window("DOGE", T0), placed_ts_ms)
    token = token_id or win.token_for(side)
    db.insert_order(
        order_id=order_id,
        client_order_id=client_order_id or f"client-{order_id}",
        exchange_order_id=None if unknown else order_id,
        window_id=win.window_id,
        asset=win.asset,
        token_id=token,
        side=side,
        limit_price=Decimal(price),
        shares=5,
        status=status,
        placed_ts_ms=placed_ts_ms,
        entry_spot_mid=Decimal(entry_spot_mid) if entry_spot_mid is not None else None,
        signal_json="{}",
        now_ms=placed_ts_ms,
    )
    quote = ActiveQuote(
        db_order_id=order_id,
        exchange_order_id=None if unknown else order_id,
        client_order_id=client_order_id or f"client-{order_id}",
        window_id=win.window_id,
        asset=win.asset,
        token_id=token,
        side=side,
        limit_price=Decimal(price),
        shares=5,
        placed_ts_ms=placed_ts_ms,
        entry_spot_mid=Decimal(entry_spot_mid) if entry_spot_mid is not None else None,
        unknown=unknown,
        lookup_ids=lookup_ids,
    )
    engine.active_quotes[order_id] = quote
    return quote


def test_engine_market_data_callbacks_and_helpers(tmp_path: Path, db: Database) -> None:
    engine, gw, hb, gamma = _engine(tmp_path, db)
    assert engine.clock_ms() == NOW_MS
    assert current_window_id("DOGE", NOW_MS) == f"doge-updown-15m-{T0}"
    window = _prime_doge(engine)
    assert window.window_id in engine.windows
    assert engine.token_index[window.up_token_id] == (window.window_id, Side.UP)
    assert engine.token_index[window.down_token_id] == (window.window_id, Side.DOWN)
    assert engine.tracked_tokens(NOW_MS) == [window.up_token_id, window.down_token_id]
    assert engine._window_for_asset_active("DOGE", NOW_MS) is not None
    assert engine._window_for_asset_active("XRP", NOW_MS) is None
    assert engine._window_for_token("UNKNOWN") is None
    # token index points to a missing window
    engine.windows.pop(window.window_id)
    assert engine._window_for_token(window.up_token_id) is None
    engine.windows[window.window_id] = window

    # callbacks ignore unknown tokens/assets and malformed quotes
    engine.on_book("UNKNOWN", [], [], NOW_MS)
    engine.on_price_change("UNKNOWN", "bid", Decimal("0.4"), 5, NOW_MS)
    engine.on_price_change(window.up_token_id, "ask", Decimal("0.59"), 7, NOW_MS)
    assert engine._book_for(window.window_id, Side.UP).best_ask() == Decimal("0.59")
    engine.on_price_change(window.up_token_id, "ask", Decimal("0.59"), 0, NOW_MS)
    assert engine._book_for(window.window_id, Side.UP).best_ask() == Decimal("0.60")
    engine.on_tick_size_change(window.up_token_id, Decimal("0.001"), NOW_MS)
    assert engine.token_ticks[window.up_token_id] == Decimal("0.001")
    engine.on_tick_size_change(window.up_token_id, Decimal("0"), NOW_MS)
    assert engine.token_ticks[window.up_token_id] == Decimal("0.001")
    engine.on_tick_size_change("UNKNOWN", Decimal("0.01"), NOW_MS)
    assert "UNKNOWN" not in engine.token_ticks

    engine.on_spot("ETH", NOW_MS, Decimal("1"), Decimal("2"))
    assert "ETH" not in engine.spots
    engine.on_spot("DOGE", NOW_MS, Decimal("2"), Decimal("1"))
    engine.on_spot("DOGE", NOW_MS, Decimal("0"), Decimal("1"))
    assert engine.spots["DOGE"] == Decimal("100")
    assert engine._spot_fresh("DOGE", NOW_MS)
    assert not engine._spot_fresh("DOGE", NOW_MS + 5001)
    assert engine._spot_fresh("XRP", 1) is False
    assert engine._book_fresh(window.window_id, Side.UP, NOW_MS)
    assert not engine._book_fresh(window.window_id, Side.UP, NOW_MS + 5001)
    assert not engine._book_fresh("missing", Side.UP, NOW_MS)
    assert isinstance(engine._book_for("missing", Side.UP), object)

    # book dict input is accepted
    engine.on_book(
        window.up_token_id,
        {Decimal("0.50"): 4},
        {Decimal("0.62"): 6},
        NOW_MS,
    )
    assert engine._book_for(window.window_id, Side.UP).best_bid() == Decimal("0.50")
    # restore happy books for later strategies if needed
    _prime_doge(engine, window=window)

    engine.seed_klines("ETH", [(0, Decimal("1"), Decimal("2"))])
    assert "ETH" not in engine.klines or not engine.klines["ETH"]
    engine.seed_klines(
        "DOGE",
        [
            (i * 60, Decimal("1"), Decimal("100") + Decimal("0.2") * (i % 2))
            for i in range(35)
        ]
        + [(9999, Decimal("1"), Decimal("0"))],
    )
    engine.on_kline("ETH", 0, NOW_MS, Decimal("1"), Decimal("2"))
    engine.on_kline("DOGE", 0, NOW_MS, Decimal("1"), Decimal("0"))
    engine.on_kline("DOGE", 99999, NOW_MS, Decimal("1"), Decimal("101"))
    assert 9999 not in engine.klines["DOGE"]
    assert engine.klines["DOGE"][99999] == Decimal("101")
    del engine.sigma_1m
    sigma = engine.sigma_1m("DOGE")
    assert sigma is not None and sigma > 0
    assert engine.sigma_1m("SOL") is None

    # resolved / stale windows are excluded from tracked tokens and active lookup
    live_window = engine.windows[window.window_id]
    live_window.resolution_side = Side.UP
    assert engine.tracked_tokens(NOW_MS) == []
    assert engine._window_for_asset_active("DOGE", NOW_MS) is None
    live_window.resolution_side = None
    live_window.t_end = T0 - 100
    assert engine.tracked_tokens(NOW_MS) == []
    assert not hb.started and gw.list_open_calls == 0 and gamma.discover_calls == []


def test_engine_window_strike_and_discovery(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        engine, _gw, _hb, _gamma = _engine(tmp_path, db, gamma=None)
        w = make_window("SOL", T0)
        stored = engine.register_window(w, NOW_MS)
        # no provider -> None
        assert await engine.ensure_window_strike(stored, NOW_MS) is None
        # existing positive strike short-circuits
        stored.open_strike = Decimal("12.5")
        assert await engine.ensure_window_strike(stored, NOW_MS) == Decimal("12.5")
        # missing strike with provider
        fresh = make_window("XRP", T0)
        stored_fresh = engine.register_window(fresh, NOW_MS)
        assert stored_fresh.open_strike is None

        async def raises(asset: str, t_start: int) -> Decimal:
            raise RuntimeError("down")

        engine.strike_provider = raises
        assert await engine.ensure_window_strike(stored_fresh, NOW_MS) is None
        assert await engine.discover_windows(NOW_MS) == 0

        async def returns_none(asset: str, t_start: int) -> None:
            return None

        engine.strike_provider = returns_none
        assert await engine.ensure_window_strike(stored_fresh, NOW_MS) is None

        async def returns_zero(asset: str, t_start: int) -> Decimal:
            return Decimal("0")

        engine.strike_provider = returns_zero
        assert await engine.ensure_window_strike(stored_fresh, NOW_MS) is None

        async def returns_strike(asset: str, t_start: int) -> Decimal:
            return Decimal("2.5")

        engine.strike_provider = returns_strike
        assert await engine.ensure_window_strike(stored_fresh, NOW_MS) == Decimal("2.5")
        assert stored_fresh.open_strike == Decimal("2.5")
        db_win = db.get_window(stored_fresh.window_id)
        assert db_win is not None and db_win.open_strike == Decimal("2.5")

        # discovery without client
        empty_engine, _g, _h, _ga = _engine(tmp_path, db, gamma=None)
        assert await empty_engine.discover_windows(NOW_MS) == 0

        # discovery filters assets and error classes
        ga = FakeGamma()
        ga.events[("DOGE", T0)] = gamma_event_dict("DOGE", T0)
        ga.events[("SOL", T0)] = DiscoveryError("not listed")
        ga.events[("XRP", T0)] = RuntimeError("boom")
        eng2, _g2, _h2, _ = _engine(tmp_path, db, gamma=ga)
        eng2.strike_provider = returns_strike
        assert await eng2.discover_windows(NOW_MS, assets=("DOGE", "SOL", "XRP", "ETH")) == 1
        assert eng2.windows[f"doge-updown-15m-{T0}"].open_strike == Decimal("2.5")
        assert ("ETH", T0, NOW_MS) not in ga.discover_calls

        # prefetch window is included once within 60s of its start
        ga2 = FakeGamma()
        ga2.events[("DOGE", T0)] = gamma_event_dict("DOGE", T0)
        ga2.events[("DOGE", T0 + 900)] = gamma_event_dict("DOGE", T0 + 900)
        eng3, _g3, _h3, _ = _engine(tmp_path, db, gamma=ga2)
        near = (T0 + 840) * 1000
        assert await eng3.discover_windows(near, gamma=ga2, assets=("DOGE",)) == 2
        assert ("DOGE", T0 + 900, near) in ga2.discover_calls

    asyncio.run(run())


def test_engine_fill_accounting_and_order_state(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        engine, gw, hb, _gamma = _engine(tmp_path, db)
        _prime_doge(engine)
        q = _add_quote(engine, db, "ord-fill")
        await engine._update_fill_from_cumulative(q, Decimal("2"), NOW_MS + 1)
        assert q.filled_shares == Decimal("2")
        assert q.filled_cost_micro == 1_100_000
        assert db.get_order("ord-fill").filled_shares == Decimal("2")  # type: ignore[union-attr]
        fills = db.list_fills()
        assert len(fills) == 1 and fills[0].shares == Decimal("2")
        assert db.active_positions()[0].shares == Decimal("2")
        # same cumulative is a no-op
        await engine._update_fill_from_cumulative(q, Decimal("2"), NOW_MS + 2)
        assert len(db.list_fills()) == 1
        # regression recorded, not applied
        await engine._update_fill_from_cumulative(q, Decimal("1"), NOW_MS + 3)
        assert any(r.startswith("order_fill_regression:") for r in engine._reconcile_mismatches)
        assert q.filled_shares == Decimal("2")
        # overfill clipped and recorded
        await engine._update_fill_from_cumulative(q, Decimal("7"), NOW_MS + 4)
        assert any(r.startswith("order_overfill:") for r in engine._reconcile_mismatches)
        assert q.filled_shares == Decimal("5")
        assert len(db.list_fills()) == 2
        assert db.list_fills()[0].shares == Decimal("3")
        assert any(e["kind"] == "fill" for e in db.recent_events())

        # _finalize_quote status/reason mapping
        for oid, status, expected_event in (
            ("q-cancel", OrderStatus.CANCELED, "order_canceled"),
            ("q-reject", OrderStatus.REJECTED, "order_rejected"),
            ("q-fill", OrderStatus.FILLED, "order_filled"),
            ("q-open", OrderStatus.OPEN, "order_terminal"),
        ):
            quote = _add_quote(engine, db, oid)
            await engine._finalize_quote(quote, status, NOW_MS, reason="why")
            assert oid not in engine.active_quotes
            rec = db.get_order(oid)
            assert rec is not None and rec.status is status
            if status is OrderStatus.CANCELED:
                assert rec.cancel_reason == "why" and rec.reject_reason is None
            elif status is OrderStatus.REJECTED:
                assert rec.reject_reason == "why"
            event = next(e for e in db.recent_events() if e["kind"] == expected_event)
            assert event["payload"]["reason"] == "why"

        # _apply_order_state: fills + terminal transitions + invalid numeric fallback
        live_q = _add_quote(engine, db, "q-live")
        await engine._apply_order_state(
            live_q,
            make_open_order("q-live", matched="2", status="LIVE"),
            NOW_MS,
        )
        assert live_q.filled_shares == Decimal("2")
        assert "q-live" in engine.active_quotes
        await engine._apply_order_state(
            live_q,
            replace(make_open_order("q-live", matched="2", status="LIVE"), size_matched="bad"),
            NOW_MS,
        )
        assert live_q.filled_shares == Decimal("2")
        await engine._apply_order_state(
            live_q,
            make_open_order("q-live", matched="2", status="CANCELED"),
            NOW_MS,
            reason_override="manual",
        )
        assert "q-live" not in engine.active_quotes
        rec = db.get_order("q-live")
        assert rec is not None and rec.status is OrderStatus.CANCELED
        assert rec.cancel_reason == "manual"

        hint_q = _add_quote(engine, db, "q-hint")
        hint_q.cancel_reason_hint = "hint"
        await engine._apply_order_state(
            hint_q,
            make_open_order("q-hint", matched="0", status="INVALID"),
            NOW_MS,
        )
        rec = db.get_order("q-hint")
        assert rec is not None and rec.cancel_reason == "hint"

        default_q = _add_quote(engine, db, "q-default")
        await engine._apply_order_state(
            default_q,
            make_open_order("q-default", matched="0", status="EXPIRED"),
            NOW_MS,
        )
        rec = db.get_order("q-default")
        assert rec is not None and rec.cancel_reason == "exchange_expired"

        full_q = _add_quote(engine, db, "q-full")
        await engine._apply_order_state(
            full_q, make_open_order("q-full", matched="5", status="MATCHED"), NOW_MS
        )
        rec = db.get_order("q-full")
        assert rec is not None and rec.status is OrderStatus.FILLED

        part_q = _add_quote(engine, db, "q-part")
        await engine._apply_order_state(
            part_q, make_open_order("q-part", matched="2", status="FILLED"), NOW_MS
        )
        rec = db.get_order("q-part")
        assert rec is not None and rec.status is OrderStatus.CANCELED
        assert rec.cancel_reason == "exchange_filled_partial"
        assert not gw.place_calls and not hb.started

    asyncio.run(run())


def test_engine_unknown_lookup_and_refresh_paths(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        engine, gw, hb, gamma = _engine(tmp_path, db)
        _prime_doge(engine)

        # unknown quote lookup failure, not found, then found
        q = _add_quote(
            engine,
            db,
            "q-unk",
            unknown=True,
            status=OrderStatus.UNKNOWN,
            lookup_ids=("a", "b"),
        )
        gw.get_order_error = RuntimeError("lookup down")
        assert await engine._lookup_unknown_quote(q, NOW_MS) is False
        assert q.unknown
        gw.get_order_error = None
        assert await engine._lookup_unknown_quote(q, NOW_MS) is False
        gw.order_states["b"] = make_open_order("b", matched="2", status="LIVE")
        assert await engine._lookup_unknown_quote(q, NOW_MS) is True
        assert not q.unknown and q.exchange_order_id == "b"
        assert q.filled_shares == Decimal("2")
        rec = db.get_order("q-unk")
        assert rec is not None and rec.status is OrderStatus.OPEN
        assert any(e["kind"] == "unknown_order_reconciled" for e in db.recent_events())

        # _refresh_quote_with_get_order: unknown delegates to lookup
        q2 = _add_quote(
            engine,
            db,
            "q-unk2",
            unknown=True,
            status=OrderStatus.UNKNOWN,
            lookup_ids=("missing",),
        )
        assert await engine._refresh_quote_with_get_order(q2, NOW_MS) is False

        # lookup raises
        q3 = _add_quote(engine, db, "q-lookup-fail")
        gw.get_order_error = RuntimeError("boom")
        assert await engine._refresh_quote_with_get_order(q3, NOW_MS) is False
        assert any(r.startswith("order_lookup_failed:q-lookup-fail") for r in engine._reconcile_mismatches)
        gw.get_order_error = None

        # get_order returns None after cancel -> finalized canceled with reason
        q4 = _add_quote(engine, db, "q-cancel-none")
        assert await engine._refresh_quote_with_get_order(
            q4, NOW_MS, after_cancel_reason="canceled_by_ttl"
        )
        rec = db.get_order("q-cancel-none")
        assert rec is not None and rec.status is OrderStatus.CANCELED
        assert rec.cancel_reason == "canceled_by_ttl"

        # get_order returns None with no cancel reason -> mismatch + not found event
        q5 = _add_quote(engine, db, "q-missing")
        assert await engine._refresh_quote_with_get_order(q5, NOW_MS)
        assert any("order_missing_on_exchange:q-missing" in r for r in engine._reconcile_mismatches)
        rec = db.get_order("q-missing")
        assert rec is not None and rec.cancel_reason == "exchange_order_not_found"

        # after cancel with partial fill -> canceled; full fill -> filled
        q6 = _add_quote(engine, db, "q-after-partial")
        gw.order_states["q-after-partial"] = make_open_order(
            "q-after-partial", matched="2", status="CANCELED"
        )
        assert await engine._refresh_quote_with_get_order(
            q6, NOW_MS, after_cancel_reason="reason"
        )
        rec = db.get_order("q-after-partial")
        assert rec is not None and rec.status is OrderStatus.CANCELED
        assert rec.filled_shares == Decimal("2")

        q7 = _add_quote(engine, db, "q-after-full")
        gw.order_states["q-after-full"] = make_open_order(
            "q-after-full", matched="5", status="FILLED"
        )
        assert await engine._refresh_quote_with_get_order(
            q7, NOW_MS, after_cancel_reason="reason"
        )
        rec = db.get_order("q-after-full")
        assert rec is not None and rec.status is OrderStatus.FILLED

        # normal state applies status
        q8 = _add_quote(engine, db, "q-normal")
        gw.order_states["q-normal"] = make_open_order("q-normal", matched="1", status="LIVE")
        assert await engine._refresh_quote_with_get_order(q8, NOW_MS)
        assert q8.filled_shares == Decimal("1")
        assert "q-normal" in engine.active_quotes

        # refresh_orders no active quotes
        engine.active_quotes.clear()
        assert await engine.refresh_orders(NOW_MS) == 0

        # list_open_orders failure
        gw2 = FakeGateway()
        engine2, _, _, _ = _engine(tmp_path, db, gateway=gw2)
        _prime_doge(engine2)

        async def fail_list() -> list[Any]:
            raise RuntimeError("list down")

        original_list = gw2.list_open_orders
        gw2.list_open_orders = fail_list  # type: ignore[method-assign]
        _add_quote(engine2, db, "r1")
        assert await engine2.refresh_orders(NOW_MS) == 0
        assert any(r.startswith("list_open_orders_failed:") for r in engine2._reconcile_mismatches)
        gw2.list_open_orders = original_list

        # known quote present in open orders, then missing but found via get_order
        gw2.open_orders = [make_open_order("r1", matched="1", status="LIVE")]
        assert await engine2.refresh_orders(NOW_MS) >= 1
        q_r1 = engine2.active_quotes["r1"]
        assert q_r1.filled_shares == Decimal("1")
        # FVM fills also place a resting TP sell; clear both before next case.
        engine2.active_quotes.clear()
        q2r = _add_quote(engine2, db, "r2")
        gw2.open_orders = []
        gw2.order_states["r2"] = make_open_order("r2", matched="3", status="LIVE")
        assert await engine2.refresh_orders(NOW_MS) == 1
        assert q2r.filled_shares == Decimal("3")
        # known missing and get_order None -> finalized and counted
        engine2.active_quotes.clear()
        q3r = _add_quote(engine2, db, "r3")
        gw2.open_orders = []
        gw2.order_states["r3"] = None
        assert await engine2.refresh_orders(NOW_MS) == 1
        assert "r3" not in engine2.active_quotes
        assert q3r.exchange_order_id == "r3"

        # unknown quote: candidate found in open orders
        _add_quote(
            engine2,
            db,
            "r4",
            unknown=True,
            status=OrderStatus.UNKNOWN,
            lookup_ids=("cand-open",),
        )
        gw2.open_orders = [make_open_order("cand-open", matched="1", status="LIVE")]
        assert await engine2.refresh_orders(NOW_MS) == 1
        assert engine2.active_quotes["r4"].exchange_order_id == "cand-open"
        assert not engine2.active_quotes["r4"].unknown
        # unknown quote with candidate not in open -> get_order lookup fallback
        engine2.active_quotes.clear()
        _add_quote(
            engine2,
            db,
            "r5",
            unknown=True,
            status=OrderStatus.UNKNOWN,
            lookup_ids=("cand-get",),
        )
        gw2.open_orders = []
        gw2.order_states["cand-get"] = make_open_order("cand-get", matched="0", status="LIVE")
        assert await engine2.refresh_orders(NOW_MS) == 0
        assert engine2.active_quotes["r5"].exchange_order_id == "cand-get"
        # unknown quote with no lookup ids skipped
        engine2.active_quotes.clear()
        _add_quote(
            engine2,
            db,
            "r6",
            unknown=True,
            status=OrderStatus.UNKNOWN,
            lookup_ids=(),
        )
        assert await engine2.refresh_orders(NOW_MS) == 0
        assert hb.started == 0 and gamma.discover_calls == []

    asyncio.run(run())


def test_engine_guard_and_cancel_batch(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        engine, gw, hb, gamma = _engine(tmp_path, db)
        _prime_doge(engine)
        # no quotes
        assert await engine.guard_open_quotes(NOW_MS) == 0

        # unknown quotes are skipped by guards
        _add_quote(
            engine,
            db,
            "u-skip",
            unknown=True,
            status=OrderStatus.UNKNOWN,
            lookup_ids=(),
        )
        assert await engine.guard_open_quotes(NOW_MS) == 0
        engine.active_quotes.clear()

        # TTL expired (25s for FVM maker) -> cancel + racing partial fill captured
        _add_quote(engine, db, "q-ttl", placed_ts_ms=NOW_MS - 25_000)
        gw.order_states["q-ttl"] = make_open_order("q-ttl", matched="1", status="CANCELED")
        assert await engine.guard_open_quotes(NOW_MS) == 1
        assert gw.cancel_calls[-1] == ["q-ttl"]
        rec = db.get_order("q-ttl")
        assert rec is not None and rec.status is OrderStatus.CANCELED
        assert rec.cancel_reason == "quote_ttl_25s"
        assert rec.filled_shares == Decimal("1")
        assert any(e["kind"] == "quote_canceled" for e in db.recent_events())

        # window ended (looked up from engine/db) triggers cancel
        old = make_window("DOGE", T0 - 900, up_token="OLD-UP", down_token="OLD-DOWN")
        engine.register_window(old, NOW_MS)
        _add_quote(
            engine,
            db,
            "q-window",
            window=old,
            token_id="OLD-UP",
            placed_ts_ms=NOW_MS - 1000,
        )
        gw.cancel_orders_result = CancelResult(canceled=("q-window",), not_canceled={})
        gw.order_states["q-window"] = None
        assert await engine.guard_open_quotes(NOW_MS) == 1
        assert "q-window" not in engine.active_quotes
        assert db.get_order("q-window").cancel_reason == "window_ended"  # type: ignore[union-attr]

        # adverse selection 8bps triggers cancel with not_canceled path
        engine.windows.pop(old.window_id, None)
        engine.spots["DOGE"] = Decimal("99.9")  # entry 100 -> -10 bps adverse for UP
        _add_quote(engine, db, "q-adv", placed_ts_ms=NOW_MS - 1000)
        gw.cancel_orders_result = CancelResult(canceled=(), not_canceled={"q-adv": "busy"})
        gw.order_states["q-adv"] = make_open_order("q-adv", matched="0", status="LIVE")
        # reset result default mechanism after this
        assert await engine.guard_open_quotes(NOW_MS) == 0
        assert "q-adv" in engine.active_quotes
        assert engine.active_quotes["q-adv"].cancel_reason_hint == "adverse_selection_2_5bps"

        # unknown cancel membership -> else refresh path; missing state with no after reason finalizes
        engine.spots["DOGE"] = Decimal("100")
        engine.active_quotes.clear()
        _add_quote(engine, db, "q-unknown-result", placed_ts_ms=NOW_MS - 46_000)
        gw.cancel_orders_result = CancelResult(canceled=(), not_canceled={"other": "x"})
        gw.order_states["q-unknown-result"] = make_open_order(
            "q-unknown-result", matched="0", status="LIVE"
        )
        assert await engine.guard_open_quotes(NOW_MS) == 0
        assert "q-unknown-result" in engine.active_quotes

        # cancel_orders exception logs event and returns 0
        engine.active_quotes.clear()
        _add_quote(engine, db, "q-cancel-exc", placed_ts_ms=NOW_MS - 46_000)

        async def cancel_fail(ids: list[str]) -> CancelResult:
            raise RuntimeError("cancel down")

        orig_cancel_orders = gw.cancel_orders
        gw.cancel_orders = cancel_fail  # type: ignore[method-assign]
        assert await engine.guard_open_quotes(NOW_MS) == 0
        assert any(e["kind"] == "cancel_orders_failed" for e in db.recent_events())
        gw.cancel_orders = orig_cancel_orders

        # unknown item passed to batch: lookup resolves but still not in known list
        engine.active_quotes.clear()
        u = _add_quote(
            engine,
            db,
            "q-batch-unknown",
            unknown=True,
            status=OrderStatus.UNKNOWN,
            lookup_ids=("cand-batch",),
        )
        gw.order_states["cand-batch"] = make_open_order("cand-batch", matched="0", status="LIVE")
        assert await engine._cancel_quote_batch([(u, "reason")], NOW_MS) == 0
        assert u.exchange_order_id == "cand-batch"

        # only-unknown batch that cannot be resolved also returns 0
        engine.active_quotes.clear()
        u2 = _add_quote(
            engine,
            db,
            "q-batch-unknown2",
            unknown=True,
            status=OrderStatus.UNKNOWN,
            lookup_ids=("missing",),
        )
        gw.order_states["missing"] = None
        assert await engine._cancel_quote_batch([(u2, "reason")], NOW_MS) == 0
        assert u2.unknown is True

        # no-trigger guard returns 0
        engine.active_quotes.clear()
        engine.spots["DOGE"] = Decimal("100")
        _add_quote(engine, db, "q-fresh", placed_ts_ms=NOW_MS - 100)
        gw.cancel_orders_result = CancelResult(canceled=(), not_canceled={})
        assert await engine.guard_open_quotes(NOW_MS) == 0
        assert hb.started == 0 and gamma.discover_calls == []

    asyncio.run(run())


def test_engine_cancel_all_orders_paths(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        engine, gw, hb, gamma = _engine(tmp_path, db)
        _prime_doge(engine)
        gw.cancel_all_error = RuntimeError("down")
        result = await engine.cancel_all_orders("reason", NOW_MS)
        assert result == CancelResult(canceled=(), not_canceled={})
        assert any(e["kind"] == "cancel_all_failed" for e in db.recent_events())
        gw.cancel_all_error = None

        # known tracked quote finalized via after-cancel lookup
        _add_quote(engine, db, "ca-known")
        gw.order_states["ca-known"] = None
        # unknown unresolved stays unknown/untracked
        _add_quote(
            engine,
            db,
            "ca-unknown",
            unknown=True,
            status=OrderStatus.UNKNOWN,
            lookup_ids=("missing",),
        )
        gw.order_states["missing"] = None
        # unknown resolved then canceled
        _add_quote(
            engine,
            db,
            "ca-unknown-found",
            unknown=True,
            status=OrderStatus.UNKNOWN,
            lookup_ids=("cand-found",),
        )
        gw.order_states["cand-found"] = make_open_order(
            "cand-found", matched="2", status="LIVE"
        )
        # untracked DB working rows: OPEN marked canceled, UNKNOWN skipped
        db.insert_order(
            order_id="db-open",
            client_order_id="client-db-open",
            exchange_order_id="db-open",
            window_id=f"doge-updown-15m-{T0}",
            asset="DOGE",
            token_id="DOGE-UP-TOKEN",
            side=Side.UP,
            limit_price=Decimal("0.55"),
            shares=5,
            status=OrderStatus.OPEN,
            placed_ts_ms=NOW_MS,
            entry_spot_mid=Decimal("100"),
            signal_json="{}",
            now_ms=NOW_MS,
        )
        db.insert_order(
            order_id="db-unknown",
            client_order_id="client-db-unknown",
            exchange_order_id=None,
            window_id=f"doge-updown-15m-{T0}",
            asset="DOGE",
            token_id="DOGE-UP-TOKEN",
            side=Side.UP,
            limit_price=Decimal("0.55"),
            shares=5,
            status=OrderStatus.UNKNOWN,
            placed_ts_ms=NOW_MS,
            entry_spot_mid=Decimal("100"),
            signal_json="{}",
            now_ms=NOW_MS,
        )
        await engine.cancel_all_orders("shutdown", NOW_MS)
        assert "ca-known" not in engine.active_quotes
        assert "ca-unknown" in engine.active_quotes
        assert "ca-unknown-found" not in engine.active_quotes
        assert db.get_order("ca-known").status is OrderStatus.CANCELED  # type: ignore[union-attr]
        assert db.get_order("ca-known").cancel_reason == "shutdown"  # type: ignore[union-attr]
        assert db.get_order("ca-unknown").status is OrderStatus.UNKNOWN  # type: ignore[union-attr]
        assert db.get_order("ca-unknown-found").status is OrderStatus.CANCELED  # type: ignore[union-attr]
        assert db.get_order("db-open").status is OrderStatus.CANCELED  # type: ignore[union-attr]
        assert db.get_order("db-unknown").status is OrderStatus.UNKNOWN  # type: ignore[union-attr]
        assert any(e["kind"] == "cancel_all_orders" for e in db.recent_events())
        assert hb.started == 0 and gamma.discover_calls == []

    asyncio.run(run())


def test_engine_settlements_and_hwm_updates(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        engine, _gw, hb, _gamma = _engine(tmp_path, db)
        w_empty = make_window(
            "DOGE", T0 - 1800, up_token="E-UP", down_token="E-DOWN", condition_id="0xempty"
        )
        engine.register_window(w_empty, NOW_MS)
        assert await engine.settle_window(w_empty, Side.UP, NOW_MS) is None
        risk = db.get_risk_state()
        assert risk is not None and risk.high_water_mark_micro == 100_000_000
        assert db.get_window(w_empty.window_id).resolution_side is Side.UP  # type: ignore[union-attr]

        # winning positions settle and raise HWM only via settlement_completed
        w = make_window(
            "SOL", T0 - 900, up_token="S-UP", down_token="S-DOWN", condition_id="0xsol"
        )
        engine.register_window(w, NOW_MS)
        db.add_position_fill(
            window_id=w.window_id,
            asset="SOL",
            token_id="S-UP",
            side=Side.UP,
            shares=Decimal("5"),
            cost_micro=2_750_000,
            ts_ms=NOW_MS,
        )
        db.add_position_fill(
            window_id=w.window_id,
            asset="SOL",
            token_id="S-DOWN",
            side=Side.DOWN,
            shares=Decimal("5"),
            cost_micro=1_500_000,
            ts_ms=NOW_MS,
        )
        settlement = await engine.settle_window(w, Side.UP, NOW_MS + 1)
        assert settlement is not None
        assert settlement.payout_micro == 5_000_000
        assert settlement.cost_micro == 4_250_000
        assert settlement.realized_pnl_micro == 750_000
        assert db.active_positions_for_window(w.window_id) == []
        assert any(e["kind"] == "window_settled" for e in db.recent_events())
        risk = db.get_risk_state()
        assert risk is not None
        assert risk.high_water_mark_micro == 105_000_000
        assert risk.kill_floor_micro == 95_000_000

        # losing settlement pays zero and does not lift HWM
        w2 = make_window(
            "XRP", T0 - 900, up_token="X-UP", down_token="X-DOWN", condition_id="0xxrp"
        )
        engine.register_window(w2, NOW_MS)
        db.add_position_fill(
            window_id=w2.window_id,
            asset="XRP",
            token_id="X-UP",
            side=Side.UP,
            shares=Decimal("5"),
            cost_micro=2_750_000,
            ts_ms=NOW_MS,
        )
        loss = await engine.settle_window(w2, Side.DOWN, NOW_MS + 2)
        assert loss is not None and loss.payout_micro == 0
        risk = db.get_risk_state()
        assert risk is not None and risk.high_water_mark_micro == 105_000_000
        assert hb.started == 0

    asyncio.run(run())


def test_engine_process_settlements_branches(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        # no gamma client -> 0
        eng0, _gw0, _hb0, _ = _engine(tmp_path, db, gamma=None)
        assert await eng0.process_settlements(NOW_MS) == 0

        gamma = FakeGamma()
        engine, _gw, hb, _ = _engine(tmp_path, db, gamma=gamma)
        now_ms = (T0 + 1000) * 1000
        cases = [
            ("MAL", T0 - 1800, MalformedOutcomePrices("bad prices")),
            ("DIS", T0 - 1500, DiscoveryError("not ready")),
            ("ERR", T0 - 1200, RuntimeError("boom")),
            ("NONE", T0 - 900, None),
            ("WIN", T0 - 600, Side.UP),
        ]
        for idx, (prefix, t_start, outcome) in enumerate(cases):
            asset = "DOGE"
            w = make_window(
                asset,
                t_start,
                up_token=f"{prefix}-UP-{idx}",
                down_token=f"{prefix}-DOWN-{idx}",
                condition_id=f"0x{prefix.lower()}",
            )
            engine.register_window(w, now_ms)
            db.add_position_fill(
                window_id=w.window_id,
                asset=asset,
                token_id=w.up_token_id,
                side=Side.UP,
                shares=Decimal("5"),
                cost_micro=2_750_000,
                ts_ms=now_ms,
            )
            gamma.outcomes[(asset, t_start)] = outcome
        settled = await engine.process_settlements(now_ms)
        assert settled == 1
        assert len(gamma.fetch_calls) == 5
        assert any(e["kind"] == "resolution_malformed" for e in db.recent_events())
        assert any(e["kind"] == "resolution_unavailable" for e in db.recent_events())
        assert any(e["kind"] == "window_settled" for e in db.recent_events())
        # failed windows still have active positions
        assert len(db.active_positions()) == 4
        assert hb.started == 0

    asyncio.run(run())


def test_engine_reconcile_risk_errors_and_onchain_mismatch(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        engine, gw, hb, gamma = _engine(tmp_path, db)

        async def balance_fail() -> BalanceView:
            raise RuntimeError("balance down")

        orig_balance = gw.get_balance_allowance
        gw.get_balance_allowance = balance_fail  # type: ignore[method-assign]
        assert await engine.reconcile_risk(NOW_MS) is None
        assert engine.last_risk_ok is False
        assert any(e["kind"] == "risk_reconciliation_error" for e in db.recent_events())
        gw.get_balance_allowance = orig_balance

        async def positions_fail() -> list[Any]:
            raise RuntimeError("positions down")

        orig_positions = gw.get_positions
        gw.get_positions = positions_fail  # type: ignore[method-assign]
        assert await engine.reconcile_risk(NOW_MS) is None
        assert any(e["kind"] == "risk_positions_error" for e in db.recent_events())
        gw.get_positions = orig_positions

        engine.onchain_balance_provider = lambda: (_ for _ in ()).throw(RuntimeError("rpc down"))
        assert await engine.reconcile_risk(NOW_MS) is None
        assert any(e["kind"] == "onchain_balance_read_error" for e in db.recent_events())
        engine.last_risk_ok = True

        engine.onchain_balance_provider = lambda: 99_000_000
        decision = await engine.reconcile_risk(NOW_MS)
        assert decision is not None
        assert decision.killswitch_latched and decision.cancel_all
        assert decision.reason is not None and "onchain_pusd_balance_mismatch" in decision.reason
        assert gw.cancel_all_calls == 1
        risk = db.get_risk_state()
        assert risk is not None and risk.killswitch_latched
        assert hb.started == 0 and gamma.discover_calls == []

    asyncio.run(run())


def test_engine_reconcile_risk_reserve_hwm_and_mismatches(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        engine, gw, hb, gamma = _engine(tmp_path, db)
        w = engine.register_window(make_window("DOGE", T0), NOW_MS)
        # Balance 12m, buy reserve 8 * .55 = 4.4m; SELL ignored
        gw.balance = BalanceView(
            balance_micro=12_000_000,
            allowances={"0xE111180000d2663C0091e4f400237545B87B996B": 10**30},
        )
        gw.open_orders = [
            make_open_order("reserve-ord", original="10", matched="2", status="LIVE"),
            make_open_order(
                "sell-ord",
                side="SELL",
                price="0.6",
                original="10",
                matched="0",
                status="LIVE",
            ),
        ]
        # DB working rows match exchange open orders to avoid untracked mismatch
        _add_quote(engine, db, "reserve-ord")
        _add_quote(engine, db, "sell-ord")
        engine.active_quotes.clear()
        db.add_position_fill(
            window_id=w.window_id,
            asset="DOGE",
            token_id="DOGE-UP-TOKEN",
            side=Side.UP,
            shares=Decimal("5"),
            cost_micro=2_750_000,
            ts_ms=NOW_MS,
        )
        sw = engine.register_window(
            make_window("SOL", T0, up_token="SOL-UP", down_token="SOL-DOWN"), NOW_MS
        )
        db.insert_settlement(
            window_id=sw.window_id,
            asset="SOL",
            winning_side=Side.UP,
            payout_micro=1_000_000,
            cost_micro=0,
            settled_ts_ms=NOW_MS,
            condition_id=sw.condition_id,
        )
        engine.onchain_balance_provider = lambda: 12_000_000
        decision = await engine.reconcile_risk(NOW_MS)
        assert decision is not None and not decision.killswitch_latched
        assert engine.latest_snapshot is not None
        assert engine.latest_snapshot.spendable_pusd_micro == 7_600_000
        assert engine.latest_snapshot.open_order_collateral_micro == 4_400_000
        assert engine.latest_snapshot.active_position_cost_micro == 2_750_000
        assert engine.latest_snapshot.unredeemed_winning_payouts_micro == 1_000_000
        assert engine.latest_snapshot.total_equity_micro == 15_750_000
        risk = db.get_risk_state()
        assert risk is not None and risk.high_water_mark_micro == 15_750_000
        assert risk.kill_floor_micro == 5_750_000

        # non-settlement update cannot raise HWM
        gw.balance = BalanceView(
            balance_micro=30_000_000,
            allowances={"0xE111180000d2663C0091e4f400237545B87B996B": 10**30},
        )
        engine.onchain_balance_provider = lambda: 30_000_000
        decision = await engine.reconcile_risk(NOW_MS + 1)
        assert decision is not None
        risk = db.get_risk_state()
        assert risk is not None and risk.high_water_mark_micro == 15_750_000
        # settlement_completed raises HWM
        decision = await engine.reconcile_risk(NOW_MS + 2, settlement_completed=True)
        assert decision is not None
        risk = db.get_risk_state()
        assert risk is not None
        expected = 30_000_000 - 4_400_000 + 4_400_000 + 2_750_000 + 1_000_000
        assert risk.high_water_mark_micro == expected
        assert risk.kill_floor_micro == expected - 10_000_000

        # Force reserve > raw balance and reconciliation mismatches
        w2 = engine.register_window(
            make_window(
                "XRP", T0, up_token="XRP-UP-TOKEN", down_token="XRP-DOWN-TOKEN"
            ),
            NOW_MS,
        )
        db.add_position_fill(
            window_id=w2.window_id,
            asset="XRP",
            token_id="XRP-UP-TOKEN",
            side=Side.UP,
            shares=Decimal("5"),
            cost_micro=2_750_000,
            ts_ms=NOW_MS,
        )
        gw.balance = BalanceView(balance_micro=1_000_000, allowances={})
        engine.onchain_balance_provider = lambda: 1_000_000
        gw.open_orders = [
            make_open_order("reserve-ord", original="10", matched="2", status="LIVE"),
            make_open_order("untracked-exchange", original="5", matched="0", status="LIVE"),
        ]
        # missing db working order
        db.insert_order(
            order_id="missing-db",
            client_order_id="c-missing-db",
            exchange_order_id="missing-db",
            window_id=w.window_id,
            asset="DOGE",
            token_id="DOGE-UP-TOKEN",
            side=Side.UP,
            limit_price=Decimal("0.55"),
            shares=5,
            status=OrderStatus.OPEN,
            placed_ts_ms=NOW_MS,
            entry_spot_mid=Decimal("100"),
            signal_json="{}",
            now_ms=NOW_MS,
        )
        # another unknown DB working row remains in working orders after cleanup
        db.insert_order(
            order_id="unknown-db",
            client_order_id="c-unknown-db",
            exchange_order_id=None,
            window_id=w.window_id,
            asset="DOGE",
            token_id="DOGE-UP-TOKEN",
            side=Side.UP,
            limit_price=Decimal("0.55"),
            shares=5,
            status=OrderStatus.UNKNOWN,
            placed_ts_ms=NOW_MS,
            entry_spot_mid=Decimal("100"),
            signal_json="{}",
            now_ms=NOW_MS,
        )
        # Local settled position should suppress false "untracked exchange position".
        db.add_position_fill(
            window_id="w-settled",
            asset="DOGE",
            token_id="SETTLED-LOCAL",
            side=Side.UP,
            shares=Decimal("5"),
            cost_micro=2_500_000,
            ts_ms=NOW_MS,
        )
        settled_row = db.active_positions_for_window("w-settled")[0]
        db.close_positions_for_window("w-settled", {settled_row.id: 0}, NOW_MS)
        gw.positions = [
            PositionView("skip-zero", "c", Decimal("0"), Decimal("0.5"), "OPEN", False),
            PositionView("skip-red", "c", Decimal("5"), Decimal("0.5"), "OPEN", True),
            PositionView(
                "skip-status", "c", Decimal("5"), Decimal("0.5"), "REDEEMABLE", False
            ),
            PositionView(
                "skip-lower-closed", "c", Decimal("5"), Decimal("0.5"), "closed", False
            ),
            PositionView("SETTLED-LOCAL", "c", Decimal("5"), Decimal("0.5"), "OPEN", False),
            PositionView("UNTRACKED", "c", Decimal("5"), Decimal("0.5"), "OPEN", False),
            PositionView(
                "XRP-UP-TOKEN", "c", Decimal("4"), Decimal("0.5"), "OPEN", False
            ),
        ]
        engine._reconcile_mismatches = ["stale_mismatch"]
        decision = await engine.reconcile_risk(NOW_MS + 3)
        assert decision is not None and decision.killswitch_latched
        assert decision.reason is not None
        assert "open_order_reserve_exceeds_balance" in decision.reason
        assert "untracked_open_orders:untracked-exchange" in decision.reason
        assert "tracked_orders_missing_on_exchange:missing-db" in decision.reason
        assert "untracked_exchange_position:UNTRACKED" in decision.reason
        assert "position_size_mismatch:XRP-UP-TOKEN" in decision.reason
        assert "untracked_exchange_position:SETTLED-LOCAL" not in decision.reason
        assert "untracked_exchange_position:skip-lower-closed" not in decision.reason
        assert "stale_mismatch" in decision.reason
        assert engine._reconcile_mismatches == []
        calls_after_first = gw.cancel_all_calls
        assert calls_after_first >= 1
        # untracked DB OPEN cleaned; UNKNOWN remains so already-latched pass cancels again
        assert db.get_order("missing-db").status is OrderStatus.CANCELED  # type: ignore[union-attr]
        assert db.get_order("unknown-db").status is OrderStatus.UNKNOWN  # type: ignore[union-attr]
        decision2 = await engine.reconcile_risk(NOW_MS + 4)
        assert decision2 is not None and decision2.killswitch_latched
        assert decision2.cancel_all is False
        assert gw.cancel_all_calls == calls_after_first + 1
        assert hb.started == 0 and gamma.discover_calls == []

    asyncio.run(run())


def test_engine_local_window_loading_and_preconditions(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        w = db.upsert_window(make_window("DOGE", T0), NOW_MS)
        engine, gw, hb, gamma = _engine(tmp_path, db)
        engine._ensure_local_windows_loaded()
        assert w.window_id in engine.windows
        assert engine.token_index[w.up_token_id] == (w.window_id, Side.UP)
        assert (w.window_id, Side.UP) in engine.books
        assert (w.window_id, Side.DOWN) in engine.books
        engine._ensure_local_windows_loaded()  # idempotent early return

        _prime_doge(engine, window=make_window("DOGE", T0))
        # risk latched
        db.insert_risk_state(100_000_000, updated_ts=NOW_MS)
        db.update_risk_state(
            high_water_mark_micro=100_000_000,
            kill_floor_micro=90_000_000,
            killswitch_latched=True,
            killswitch_reason="latched",
            killswitch_ts=NOW_MS,
            updated_ts=NOW_MS,
        )
        assert await engine.place_entries(NOW_MS) == 0
        db.reset_killswitch(NOW_MS)

        # session blackout blocks entries before any other check
        blackout_ms = int(datetime(2026, 1, 15, 17, 0, tzinfo=UTC).timestamp() * 1000)
        assert await engine.place_entries(blackout_ms) == 0

        # heartbeat missing/unhealthy
        saved_hb = engine.heartbeat
        engine.heartbeat = None
        assert await engine.place_entries(NOW_MS) == 0
        engine.heartbeat = saved_hb
        hb.healthy = False
        assert await engine.place_entries(NOW_MS) == 0
        hb.healthy = True

        # last risk not ok
        engine.last_risk_ok = False
        assert await engine.place_entries(NOW_MS) == 0
        engine.last_risk_ok = True

        # global slot cap
        for asset in ("DOGE", "XRP", "SOL"):
            db.insert_order(
                order_id=f"slot-{asset}",
                client_order_id=f"c-slot-{asset}",
                exchange_order_id=f"slot-{asset}",
                window_id=w.window_id,
                asset=asset,
                token_id=w.up_token_id,
                side=Side.UP,
                limit_price=Decimal("0.55"),
                shares=5,
                status=OrderStatus.OPEN,
                placed_ts_ms=NOW_MS,
                entry_spot_mid=Decimal("100"),
                signal_json="{}",
                now_ms=NOW_MS,
            )
        assert await engine.place_entries(NOW_MS) == 0
        # cooldown / no active windows don't reach order submission
        assert gw.place_calls == []
        assert gw.balance_calls == 0 and hb.started == 0 and gamma.discover_calls == []

    asyncio.run(run())


def test_engine_place_entries_data_gates_and_errors(
    tmp_path: Path, db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        engine, gw, hb, gamma = _engine(
            tmp_path, db, settings=make_settings(tmp_path, fvm_enabled=True)
        )
        w = engine.register_window(make_window("DOGE", T0), NOW_MS)
        # no spot -> skip
        assert await engine.place_entries(NOW_MS) == 0
        # stale spot
        engine.on_spot("DOGE", NOW_MS - 6000, Decimal("99.9"), Decimal("100.1"))
        assert await engine.place_entries(NOW_MS) == 0
        # fresh spot, missing books
        engine.on_spot("DOGE", NOW_MS, Decimal("99.9"), Decimal("100.1"))
        assert await engine.place_entries(NOW_MS) == 0
        # stale down book / one-sided down book
        engine.on_book(w.up_token_id, [(Decimal("0.54"), 10)], [(Decimal("0.60"), 10)], NOW_MS)
        engine.on_book(w.down_token_id, [(Decimal("0.30"), 10)], [(Decimal("0.40"), 10)], NOW_MS - 6000)
        assert await engine.place_entries(NOW_MS) == 0
        engine.on_book(w.down_token_id, [], [(Decimal("0.40"), 10)], NOW_MS)
        assert await engine.place_entries(NOW_MS) == 0
        engine.on_book(w.down_token_id, [(Decimal("0.30"), 10)], [(Decimal("0.40"), 10)], NOW_MS)
        # missing sigma -> plan None
        engine.sigma_1m = lambda asset: None  # type: ignore[method-assign]
        assert await engine.place_entries(NOW_MS) == 0
        engine.sigma_1m = lambda asset: 0.005  # type: ignore[method-assign]
        # no strike provider -> skip
        assert await engine.place_entries(NOW_MS) == 0

        async def no_strike(asset: str, t_start: int) -> None:
            return None

        engine.strike_provider = no_strike
        assert await engine.place_entries(NOW_MS) == 0

        async def raises_strike(asset: str, t_start: int) -> Decimal:
            raise RuntimeError("strike down")

        engine.strike_provider = raises_strike
        assert await engine.place_entries(NOW_MS) == 0

        async def good_strike(asset: str, t_start: int) -> Decimal:
            return Decimal("99.1")

        engine.strike_provider = good_strike
        # preflight failure
        orig_preflight = gw.preflight

        async def bad_preflight(token_id: str) -> Preflight:
            raise PreflightError("tick unavailable")

        gw.preflight = bad_preflight  # type: ignore[method-assign]
        assert await engine.place_entries(NOW_MS) == 0
        assert any(e["kind"] == "entry_preflight_failed" for e in db.recent_events())
        gw.preflight = orig_preflight  # type: ignore[method-assign]

        # balance/list error
        orig_balance = gw.get_balance_allowance

        async def bad_balance() -> BalanceView:
            raise RuntimeError("balance down")

        gw.get_balance_allowance = bad_balance  # type: ignore[method-assign]
        assert await engine.place_entries(NOW_MS) == 0
        assert any(e["kind"] == "entry_balance_error" for e in db.recent_events())
        gw.get_balance_allowance = orig_balance  # type: ignore[method-assign]

        # allowance None and too low
        ex = "0xE111180000d2663C0091e4f400237545B87B996B"
        gw.balance = BalanceView(balance_micro=100_000_000, allowances={})
        assert await engine.place_entries(NOW_MS) == 0
        assert any(e["kind"] == "entry_blocked_insufficient_allowance" for e in db.recent_events())
        gw.balance = BalanceView(balance_micro=100_000_000, allowances={ex: 10})
        assert await engine.place_entries(NOW_MS) == 0

        # min liquid
        gw.balance = BalanceView(balance_micro=37_000_000, allowances={ex: 10**30})
        assert await engine.place_entries(NOW_MS) == 0
        assert any(e["kind"] == "entry_blocked_min_liquid" for e in db.recent_events())

        # submit validation error -> cooldown
        gw.balance = BalanceView(balance_micro=100_000_000, allowances={ex: 10**30})
        orig_place = gw.place_post_only_buy

        async def bad_place(**kwargs: Any) -> Any:
            raise OrderValidationError("invalid")

        gw.place_post_only_buy = bad_place  # type: ignore[method-assign]
        assert await engine.place_entries(NOW_MS) == 0
        assert any(e["kind"] == "entry_order_validation_failed" for e in db.recent_events())
        # cooldown blocks an immediate retry after restoring method
        gw.place_post_only_buy = orig_place  # type: ignore[method-assign]
        assert await engine.place_entries(NOW_MS + 500) == 0

        # generic submit error at expiry of cooldown
        async def generic_place(**kwargs: Any) -> Any:
            raise RuntimeError("network down")

        gw.place_post_only_buy = generic_place  # type: ignore[method-assign]
        assert await engine.place_entries(NOW_MS + 1000) == 0
        assert any(e["kind"] == "entry_order_submit_error" for e in db.recent_events())
        gw.place_post_only_buy = orig_place  # type: ignore[method-assign]

        # plan gate branches via monkeypatch
        def make_plan(
            *,
            strategy: Any = Strategy.FAIR_VALUE_MAKER,
            stage: Any = Stage.STAGE_EARLY,
            shares: int = 5,
            p_model: float = 0.65,
            favored_ask: str = "0.60",
            limit_price: str = "0.55",
        ) -> OrderPlan:
            return OrderPlan(
                strategy=strategy,
                stage=stage,
                side=Side.UP,
                limit_price=Decimal(limit_price),
                shares=shares,
                snapshot={"p_model": p_model, "favored_ask": favored_ask},
            )

        for plan in (
            make_plan(strategy="bad"),
            make_plan(stage="bad"),
            make_plan(shares=4),
        ):
            monkeypatch.setattr(engine_module, "evaluate_fair_value_maker", lambda inp, p=plan: p)
            assert await engine.place_entries(NOW_MS + 2000) == 0
        # price helper rejects low edge
        monkeypatch.setattr(
            engine_module,
            "evaluate_fair_value_maker",
            lambda inp: make_plan(p_model=0.50),
        )
        assert await engine.place_entries(NOW_MS + 2000) == 0

        # accepted happy path
        monkeypatch.setattr(
            engine_module,
            "evaluate_fair_value_maker",
            lambda inp: make_plan(),
        )
        gw.attempts = [make_attempt(order_id="ord-ok", client_order_id="client-ok")]
        assert await engine.place_entries(NOW_MS + 2000) == 1
        assert len(gw.place_calls) == 1
        call = gw.place_calls[0]
        assert call["token_id"] == "DOGE-UP-TOKEN"
        assert call["price"] == Decimal("0.55")
        assert call["shares"] == 5
        assert call["best_ask"] == Decimal("0.60")
        rec = db.get_order("ord-ok")
        assert rec is not None and rec.status is OrderStatus.OPEN
        assert engine.open_quote_ids() == ["ord-ok"]
        assert any(e["kind"] == "order_placed" for e in db.recent_events())
        # slot dedupe prevents duplicate asset working order
        assert await engine.place_entries(NOW_MS + 2000) == 0
        assert len(gw.place_calls) == 1
        assert hb.started == 0 and gamma.discover_calls == []

    asyncio.run(run())


def test_engine_entry_price_helper_direct(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        engine, _gw, _hb, _ = _engine(tmp_path, db)
        pf = make_preflight(tick="0.01")

        def plan(limit: str = "0.55", p_model: float = 0.65) -> OrderPlan:
            return OrderPlan(
                strategy=Strategy.FAIR_VALUE_MAKER,
                stage=Stage.STAGE_EARLY,
                side=Side.UP,
                limit_price=Decimal(limit),
                shares=5,
                snapshot={"p_model": p_model},
            )

        assert (
            await engine._entry_price_after_preflight(
                plan(limit="0.05"), make_preflight(tick="0.1"), Decimal("0.60")
            )
            is None
        )
        assert (
            await engine._entry_price_after_preflight(
                plan(limit="0.55"), pf, Decimal("0.55")
            )
            is None
        )
        assert (
            await engine._entry_price_after_preflight(
                plan(p_model=0.54), pf, Decimal("0.60")
            )
            is None
        )
        assert (
            await engine._entry_price_after_preflight(plan(), pf, Decimal("0.60"))
            == Decimal("0.55")
        )

    asyncio.run(run())


def test_engine_rejected_and_ambiguous_submission(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        fvm_settings = make_settings(tmp_path, fvm_enabled=True)
        engine, gw, hb, gamma = _engine(tmp_path, db, settings=fvm_settings)
        _prime_doge(engine)
        gw.attempts = [
            make_attempt(
                status="rejected",
                order_id=None,
                client_order_id="0xclient",
                reason="bad price",
                code="400",
            )
        ]
        assert await engine.place_entries(NOW_MS) == 0
        rec = db.get_order("0xclient")
        assert rec is not None and rec.status is OrderStatus.REJECTED
        assert rec.reject_reason == "400: bad price"
        assert any(e["kind"] == "order_rejected" for e in db.recent_events())
        # cooldown active
        assert await engine.place_entries(NOW_MS) == 0
        assert len(gw.place_calls) == 1

        # ambiguous submission latches risk killswitch and cancels all
        engine2, _gw2, hb2, gamma2 = _engine(tmp_path, db, settings=fvm_settings)
        _prime_doge(engine2)
        # ensure clean risk state for fresh latch in a separate temp db
        db2 = Database(tmp_path / "ambig.db")
        try:
            engine3, gw3, hb3, gamma3 = _engine(tmp_path, db2, settings=fvm_settings)
            _prime_doge(engine3)
            gw3.attempts = [
                make_attempt(
                    status="unknown",
                    order_id=None,
                    client_order_id="0xunk",
                    candidates=("0xunk", "0xunk2"),
                    reason="timeout",
                )
            ]
            assert await engine3.place_entries(NOW_MS) == 0
            rec = db2.get_order("0xunk")
            assert rec is not None and rec.status is OrderStatus.UNKNOWN
            assert "0xunk" in engine3.active_quotes
            assert engine3.active_quotes["0xunk"].unknown is True
            assert any(e["kind"] == "order_submission_unknown" for e in db2.recent_events())
            risk = db2.get_risk_state()
            assert risk is not None and risk.killswitch_latched
            assert "ambiguous_order_submission:0xunk" in (risk.killswitch_reason or "")
            assert gw3.cancel_all_calls >= 1
            assert hb3.started == 0 and gamma3.discover_calls == []
        finally:
            db2.close()
        assert hb.started == 0 and gamma.discover_calls == []
        assert hb2.started == 0 and gamma2.discover_calls == []

    asyncio.run(run())


def test_engine_startup_session_and_tick(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        pre = db.upsert_window(make_window("DOGE", T0), NOW_MS)
        fvm_settings = make_settings(tmp_path, fvm_enabled=True)
        engine, gw, hb, gamma = _engine(tmp_path, db, settings=fvm_settings)
        # startup list failure still runs unconditional cancel-all
        async def fail_list() -> list[Any]:
            raise RuntimeError("list down")

        orig_list = gw.list_open_orders
        gw.list_open_orders = fail_list  # type: ignore[method-assign]
        await engine.startup(NOW_MS)
        assert engine._startup_done
        assert gw.cancel_all_calls == 1
        assert pre.window_id in engine.windows
        assert any(e["kind"] == "startup_list_orders_failed" for e in db.recent_events())
        assert any(e["kind"] == "engine_startup" for e in db.recent_events())
        gw.list_open_orders = orig_list  # type: ignore[method-assign]

        # _handle_session wind-down cancels once per minute and resets outside wind-down
        wd_ms = int(datetime(2026, 1, 15, 15, 59, tzinfo=UTC).timestamp() * 1000)
        before = gw.cancel_all_calls
        await engine._handle_session(wd_ms)
        assert gw.cancel_all_calls == before + 1
        key = engine._winddown_key
        assert key is not None
        assert any(e["kind"] == "session_wind_down_cancel_all" for e in db.recent_events())
        await engine._handle_session(wd_ms + 1000)
        assert gw.cancel_all_calls == before + 1
        # blackout resets key
        await engine._handle_session(wd_ms + 60_000)
        assert engine._winddown_key is None
        # next day's wind-down triggers again
        await engine._handle_session(wd_ms + 86_400_000)
        assert gw.cancel_all_calls == before + 2
        # exception branch logs event and does not update key
        engine._winddown_key = None

        async def fail_cancel_all(reason: str, now_ms: int) -> CancelResult:
            raise RuntimeError("cancel all exploded")

        orig_cancel_all = engine.cancel_all_orders
        engine.cancel_all_orders = fail_cancel_all  # type: ignore[method-assign]
        await engine._handle_session(wd_ms)
        assert engine._winddown_key is None
        assert any(e["kind"] == "session_winddown_cancel_error" for e in db.recent_events())
        engine.cancel_all_orders = orig_cancel_all  # type: ignore[method-assign]

        # full tick: risk bootstrap, entry placement, refresh, interval skips
        engine2, gw2, _hb2, _gamma2 = _engine(tmp_path, db, settings=fvm_settings)
        _prime_doge(engine2)
        assert await engine2.tick(NOW_MS) == NOW_MS
        assert len(engine2.active_quotes) == 1
        assert db.get_risk_state() is not None
        order_id = next(iter(engine2.active_quotes))

        # next tick without open order state first fetches open orders -> get_order missing finalizes
        # keep it open via gateway state so refresh records a partial fill
        gw2.open_orders = [make_open_order(order_id, matched="1", status="LIVE")]
        # tick at +600 triggers refresh because _last_poll_ms is still None
        await engine2.tick(NOW_MS + 600)
        assert engine2.active_quotes[order_id].filled_shares == Decimal("1")
        assert engine2._last_poll_ms == NOW_MS + 600
        # fast tick skips refresh/risk/settlement by intervals
        gw2.open_orders = [make_open_order(order_id, matched="2", status="LIVE")]
        await engine2.tick(NOW_MS + 900)
        assert engine2.active_quotes[order_id].filled_shares == Decimal("1")
        assert engine2._last_poll_ms == NOW_MS + 600
        # once poll interval elapses, fill 2 is applied and risk also refreshes
        await engine2.tick(NOW_MS + 1600)
        assert engine2.active_quotes[order_id].filled_shares == Decimal("2")
        assert engine2._last_risk_ms == NOW_MS + 1600
        # another fast tick does not re-poll or change fills
        await engine2.tick(NOW_MS + 2000)
        assert engine2.active_quotes[order_id].filled_shares == Decimal("2")
        assert engine2._last_poll_ms == NOW_MS + 1600
        assert hb.started == 0 and gamma.discover_calls == []

    asyncio.run(run())


def test_engine_tick_skips_when_entries_disallowed(tmp_path: Path, db: Database) -> None:
    async def run() -> None:
        engine, gw, hb, gamma = _engine(
            tmp_path,
            db,
            risk_interval_ms=100_000,
            settlement_interval_ms=100_000,
        )
        blackout_ms = int(datetime(2026, 1, 15, 17, 0, tzinfo=UTC).timestamp() * 1000)
        await engine.tick(blackout_ms)
        assert engine.latest_decision is not None
        # latched risk blocks entries even at allowed session time
        db.update_risk_state(
            high_water_mark_micro=100_000_000,
            kill_floor_micro=90_000_000,
            killswitch_latched=True,
            killswitch_reason="manual",
            killswitch_ts=blackout_ms,
            updated_ts=blackout_ms,
        )
        engine._last_session = None
        await engine.tick(blackout_ms - 1)  # still blackout hour, no entries
        # set last_risk_ok false and ensure tick still returns and no submission
        engine.last_risk_ok = False
        await engine.tick(NOW_MS)
        assert not gw.place_calls
        assert hb.started == 0 and gamma.discover_calls == []

    asyncio.run(run())
