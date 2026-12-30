from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import replace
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
from turbo_edge_live import smoke_test
from turbo_edge_live.db import Database
from turbo_edge_live.discovery import DiscoveryError, MalformedOutcomePrices
from turbo_edge_live.domain import OrderStatus, Side
from turbo_edge_live.gateway import (
    BookSnapshot,
    CancelResult,
    GatewayError,
    PreflightError,
)
from turbo_edge_live.smoke_test import (
    SmokeResult,
    run_smoke_test,
    smoke_bid_price,
)

# 2 seconds before the end of the 15m window keeps resolution polling short.
NOW_MS = (T0 + 898) * 1000


class FakeClock:
    def __init__(self, ms: int = NOW_MS) -> None:
        self.ms = ms
        self.sleeps: list[float] = []

    def __call__(self) -> int:
        return self.ms

    def advance(self, ms: int) -> None:
        self.ms += int(ms)

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.ms += max(1, round(seconds * 1000))


class FakeChain:
    def __init__(self, tx_hash: str = "0xtx", error: Exception | None = None) -> None:
        self.tx_hash = tx_hash
        self.error = error
        self.calls: list[str] = []

    def redeem_positions(self, condition_id: str) -> str:
        self.calls.append(condition_id)
        if self.error is not None:
            raise self.error
        return self.tx_hash


class StopFailHeartbeat(FakeHeartbeat):
    async def stop(self) -> None:
        self.stopped += 1
        raise RuntimeError("heartbeat stop failed")


class OwnedGateway(FakeGateway):
    def __init__(self) -> None:
        super().__init__()
        self.closed = 0

    async def aclose(self) -> None:
        self.closed += 1
        raise RuntimeError("gateway close error")


class OwnedGamma(FakeGamma):
    def __init__(self) -> None:
        super().__init__()
        self.closed = 0

    async def aclose(self) -> None:
        self.closed += 1
        raise RuntimeError("gamma close error")


def _setup(
    tmp_path: Path,
    db: Database,
    *,
    now_ms: int = NOW_MS,
) -> tuple[Any, FakeGateway, FakeGamma, FakeHeartbeat, FakeChain, FakeClock]:
    settings = make_settings(tmp_path)
    gw = FakeGateway()
    gamma = FakeGamma()
    gamma.events[("DOGE", T0)] = gamma_event_dict("DOGE", T0)
    gamma.outcomes[("DOGE", T0)] = Side.UP
    gw.books["DOGE-UP-TOKEN"] = BookSnapshot(
        token_id="DOGE-UP-TOKEN",
        bids=(),
        asks=((Decimal("0.50"), 10),),
    )
    gw.order_states["ord-1"] = make_open_order(
        "ord-1",
        token_id="DOGE-UP-TOKEN",
        price="0.45",
        matched="0",
        status="LIVE",
    )
    hb = FakeHeartbeat()
    chain = FakeChain()
    clock = FakeClock(now_ms)
    return settings, gw, gamma, hb, chain, clock


def _execute(
    settings: Any,
    gw: Any,
    gamma: Any,
    db: Database | None,
    hb: Any,
    chain: Any,
    clock: FakeClock,
    **kwargs: Any,
) -> SmokeResult:
    return asyncio.run(
        run_smoke_test(
            settings,
            gateway=gw,
            gamma=gamma,
            db=db,
            chain=chain,
            heartbeat=hb,
            clock_ms=clock,
            sleep=clock.sleep,
            **kwargs,
        )
    )


def _event_kinds(db: Database, limit: int = 100) -> list[str]:
    return [event["kind"] for event in db.recent_events(limit=limit)]


def test_smoke_bid_price_and_book_helpers() -> None:
    assert smoke_bid_price(None, Decimal("0.01")) is None
    assert smoke_bid_price(Decimal("0"), Decimal("0.01")) is None
    assert smoke_bid_price(Decimal("0.50"), Decimal("0")) is None
    assert smoke_bid_price(Decimal("0.50"), Decimal("0.25")) is None
    assert smoke_bid_price(Decimal("0.45"), Decimal("0.01")) is None
    assert smoke_bid_price(Decimal("0.46"), Decimal("0.01")) == Decimal("0.45")
    assert smoke_bid_price(Decimal("0.50"), Decimal("0.01")) == Decimal("0.45")

    assert smoke_test._book_best_ask(BookSnapshot("t", (), ())) is None
    assert (
        smoke_test._book_best_ask(
            BookSnapshot("t", (), ((Decimal("0.50"), 0),))
        )
        is None
    )
    assert smoke_test._book_best_ask(
        BookSnapshot(
            "t",
            (),
            (
                (Decimal("0.51"), 2),
                (Decimal("0.48"), 9),
                (Decimal("0.50"), 0),
            ),
        )
    ) == Decimal("0.48")


def test_apply_smoke_fill_clamps_and_dedupes(db: Database) -> None:
    window = make_window("DOGE", T0)
    db.upsert_window(window, 1)
    cumulative, notional = smoke_test._apply_smoke_fill(
        db,
        order_id="o1",
        window=window,
        token_id=window.up_token_id,
        side=Side.UP,
        price=Decimal("0.45"),
        previous_cumulative=Decimal("2"),
        cumulative=Decimal("9"),
        now_ms=100,
    )
    assert cumulative == Decimal("5")
    assert notional == 1_350_000
    fills = db.list_fills()
    assert len(fills) == 1
    assert fills[0].shares == Decimal("3")
    assert fills[0].notional_micro == 1_350_000

    again_cumulative, again_notional = smoke_test._apply_smoke_fill(
        db,
        order_id="o1",
        window=window,
        token_id=window.up_token_id,
        side=Side.UP,
        price=Decimal("0.45"),
        previous_cumulative=Decimal("5"),
        cumulative=Decimal("6"),
        now_ms=200,
    )
    assert again_cumulative == Decimal("5")
    assert again_notional == 0
    assert len(db.list_fills()) == 1
    assert "smoke_fill" in _event_kinds(db)


def test_smoke_validation_errors(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    with pytest.raises(ValueError, match="asset must be one of"):
        asyncio.run(run_smoke_test(settings, asset="BTC", shares=5))
    with pytest.raises(ValueError, match="exactly 5 shares"):
        asyncio.run(run_smoke_test(settings, asset="DOGE", shares=4))


def test_smoke_discovery_retries_then_fails(tmp_path: Path, db: Database) -> None:
    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    gamma.events[("DOGE", T0)] = DiscoveryError("gamma down")
    result = _execute(
        settings, gw, gamma, db, hb, chain, clock, discover_attempts=2
    )
    assert result.success is False
    assert result.status == "failed"
    assert result.window_id is None
    assert "window discovery failed" in result.message
    assert "gamma down" in result.message
    assert len(gamma.discover_calls) == 2
    assert hb.started == 1
    assert hb.stopped == 1
    assert gw.cancel_all_calls == 1


def test_smoke_book_fetch_failure(tmp_path: Path, db: Database) -> None:
    class BrokenBookGateway(FakeGateway):
        async def get_order_book(self, token_id: str) -> Any:
            raise GatewayError("book down")

    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw = BrokenBookGateway()
    result = _execute(settings, gw, gamma, db, hb, chain, clock)
    assert result.success is False
    assert result.window_id == f"doge-updown-15m-{T0}"
    assert "order book fetch failed: GatewayError: book down" in result.message
    assert hb.stopped == 1


def test_smoke_no_safe_bid_and_preflight_failures(
    tmp_path: Path, db: Database
) -> None:
    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw.books.clear()
    result = _execute(settings, gw, gamma, db, hb, chain, clock)
    assert result.success is False
    assert "no safe post-only bid in $0.40-$0.50 below best ask" in result.message
    assert "preflight:" not in result.message
    assert gw.place_calls == []

    class PreflightFailGateway(FakeGateway):
        async def preflight(self, token_id: str) -> Any:
            raise PreflightError("preflight down")

    gw2 = PreflightFailGateway()
    gw2.books = {
        "DOGE-UP-TOKEN": BookSnapshot(
            "DOGE-UP-TOKEN", (), ((Decimal("0.50"), 5),)
        ),
        "DOGE-DOWN-TOKEN": BookSnapshot(
            "DOGE-DOWN-TOKEN", (), ((Decimal("0.49"), 5),)
        ),
    }
    hb2 = FakeHeartbeat()
    chain2 = FakeChain()
    clock2 = FakeClock()
    settings2, _, gamma2, _, _, _ = _setup(tmp_path, db)
    result2 = _execute(settings2, gw2, gamma2, db, hb2, chain2, clock2)
    assert result2.success is False
    assert "preflight: preflight down" in result2.message
    assert len(gamma2.discover_calls) == 1


def test_smoke_skips_invalid_bid_candidate_and_chooses_down(
    tmp_path: Path, db: Database
) -> None:
    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw.preflights["DOGE-UP-TOKEN"] = make_preflight("DOGE-UP-TOKEN", tick="0.25")
    gw.books = {
        "DOGE-UP-TOKEN": BookSnapshot(
            "DOGE-UP-TOKEN", (), ((Decimal("0.55"), 5),)
        ),
        "DOGE-DOWN-TOKEN": BookSnapshot(
            "DOGE-DOWN-TOKEN", (), ((Decimal("0.50"), 5),)
        ),
    }
    gw.order_states["ord-1"] = make_open_order(
        "ord-1",
        token_id="DOGE-DOWN-TOKEN",
        price="0.45",
        matched="5",
        status="MATCHED",
    )
    gamma.outcomes[("DOGE", T0)] = Side.DOWN
    result = _execute(
        settings, gw, gamma, db, hb, chain, clock, resolution_timeout_s=5.0
    )
    assert result.success is True
    assert result.side is Side.DOWN
    assert result.token_id == "DOGE-DOWN-TOKEN"
    assert result.bid_price == Decimal("0.45")
    assert result.winning_side is Side.DOWN
    assert result.status == "settled"
    assert gw.place_calls[0]["token_id"] == "DOGE-DOWN-TOKEN"
    assert gw.place_calls[0]["price"] == Decimal("0.45")


def test_smoke_place_exception(tmp_path: Path, db: Database) -> None:
    class PlaceRaiseGateway(FakeGateway):
        async def place_post_only_buy(self, **kwargs: Any) -> Any:
            self.place_calls.append(kwargs)
            raise GatewayError("sign failed")

    settings, _, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw = PlaceRaiseGateway()
    gw.books["DOGE-UP-TOKEN"] = BookSnapshot(
        "DOGE-UP-TOKEN", (), ((Decimal("0.50"), 5),)
    )
    result = _execute(settings, gw, gamma, db, hb, chain, clock)
    assert result.success is False
    assert result.status == "failed"
    assert "order submission failed before post: GatewayError: sign failed" in (
        result.message
    )
    assert result.window_id == f"doge-updown-15m-{T0}"
    assert result.side is Side.UP
    assert result.bid_price == Decimal("0.45")
    assert result.cost_micro == 2_250_000
    assert hb.stopped == 1


def test_smoke_rejected_and_stop_failure_suppressed(
    tmp_path: Path, db: Database
) -> None:
    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw.attempts = [
        make_attempt(
            status="rejected", order_id=None, reason="cross", code="400"
        )
    ]
    hb = StopFailHeartbeat()
    result = _execute(settings, gw, gamma, db, hb, chain, clock)
    assert result.success is False
    assert result.status == "rejected"
    assert result.order_id is None
    assert "order rejected: 400: cross" in result.message
    assert "smoke_order_rejected" in _event_kinds(db)
    assert hb.stopped == 1
    assert db.list_orders() == []


def test_smoke_unknown_resolved_after_flaky_lookup(
    tmp_path: Path, db: Database
) -> None:
    class FlakyLookupGateway(FakeGateway):
        def __init__(self) -> None:
            super().__init__()
            self.raised = False

        async def get_order(self, order_id: str) -> Any:
            self.get_order_calls.append(order_id)
            if not self.raised:
                self.raised = True
                raise GatewayError("lookup timeout")
            return self.order_states.get(order_id)

    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw = FlakyLookupGateway()
    gw.books["DOGE-UP-TOKEN"] = BookSnapshot(
        "DOGE-UP-TOKEN", (), ((Decimal("0.50"), 5),)
    )
    gw.attempts = [
        make_attempt(
            status="unknown",
            order_id=None,
            client_order_id="client-u",
            candidates=("cand-1", "cand-2"),
            reason="request timeout",
        )
    ]
    gw.order_states["cand-2"] = make_open_order(
        "cand-2",
        token_id="DOGE-UP-TOKEN",
        price="0.45",
        matched="5",
        status="MATCHED",
    )
    result = _execute(
        settings, gw, gamma, db, hb, chain, clock, resolution_timeout_s=5.0
    )
    assert result.success is True
    assert result.status == "settled"
    assert result.order_id == "cand-2"
    assert gw.get_order_calls[:2] == ["cand-1", "cand-2"]
    assert gw.cancel_all_calls == 2
    rec = db.get_order("cand-2")
    assert rec is not None
    assert rec.status is OrderStatus.FILLED
    assert chain.calls


def test_smoke_unknown_unresolved_cancel_all_success(
    tmp_path: Path, db: Database
) -> None:
    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw.attempts = [
        make_attempt(
            status="unknown",
            order_id=None,
            candidates=("missing",),
            reason="timeout",
        )
    ]
    result = _execute(settings, gw, gamma, db, hb, chain, clock)
    assert result.success is False
    assert result.status == "unknown"
    assert "order submission unresolved: timeout" in result.message
    assert gw.cancel_all_calls == 2
    assert "smoke_order_unknown" in _event_kinds(db)
    assert hb.stopped == 1


def test_smoke_unknown_unresolved_cancel_all_failure_retries_in_finally(
    tmp_path: Path, db: Database
) -> None:
    class FailSecondCancelAllGateway(FakeGateway):
        async def cancel_all(self) -> CancelResult:
            self.cancel_all_calls += 1
            if self.cancel_all_calls == 2:
                raise GatewayError("cancel all down")
            return self.cancel_all_result

    settings, _, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw = FailSecondCancelAllGateway()
    gw.books["DOGE-UP-TOKEN"] = BookSnapshot(
        "DOGE-UP-TOKEN", (), ((Decimal("0.50"), 5),)
    )
    gw.attempts = [
        make_attempt(
            status="unknown",
            order_id=None,
            candidates=("missing",),
            reason="timeout",
        )
    ]
    result = _execute(settings, gw, gamma, db, hb, chain, clock)
    assert result.success is False
    assert result.status == "unknown"
    assert gw.cancel_all_calls == 3
    assert "smoke_cancel_all_failed" in _event_kinds(db)
    assert hb.stopped == 1


def test_smoke_ttl_zero_fill_cancel_success(
    tmp_path: Path, db: Database
) -> None:
    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    result = _execute(
        settings,
        gw,
        gamma,
        db,
        hb,
        chain,
        clock,
        fill_timeout_s=1.0,
        poll_interval_s=1.0,
    )
    assert result.success is True
    assert result.status == "canceled_unfilled"
    assert result.canceled_remaining is True
    assert result.filled_shares == Decimal("0")
    assert result.winning_side is None
    assert result.settlement_payout_micro is None
    assert result.redeemed_tx_hash is None
    assert result.cost_micro == 2_250_000
    assert gw.cancel_calls == [["ord-1"]]
    assert chain.calls == []
    assert hb.started == 1
    assert hb.stopped == 1
    rec = db.get_order("ord-1")
    assert rec is not None
    assert rec.status is OrderStatus.CANCELED
    assert rec.cancel_reason == "smoke_ttl_25s"
    kinds = _event_kinds(db)
    assert "smoke_ttl_cancel" in kinds
    assert "smoke_window_discovered" in kinds
    assert db.list_fills() == []


def test_smoke_ttl_partial_fill_then_settles(
    tmp_path: Path, db: Database
) -> None:
    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw.order_states["ord-1"] = make_open_order(
        "ord-1",
        token_id="DOGE-UP-TOKEN",
        price="0.45",
        matched="2",
        status="LIVE",
    )
    result = _execute(
        settings,
        gw,
        gamma,
        db,
        hb,
        chain,
        clock,
        fill_timeout_s=1.0,
        poll_interval_s=1.0,
        resolution_timeout_s=5.0,
    )
    assert result.success is True
    assert result.status == "settled"
    assert result.filled_shares == Decimal("2")
    assert result.canceled_remaining is True
    assert result.settlement_payout_micro == 2_000_000
    assert result.redeemed_tx_hash == "0xtx"
    assert result.winning_side is Side.UP
    assert chain.calls == ["0x" + "cd" * 32]
    fills = db.list_fills()
    assert len(fills) == 1
    assert fills[0].shares == Decimal("2")
    assert fills[0].notional_micro == 900_000
    rec = db.get_order("ord-1")
    assert rec is not None
    assert rec.status is OrderStatus.CANCELED
    assert rec.filled_shares == Decimal("2")
    settlement = db.get_settlement_by_window(f"doge-updown-15m-{T0}")
    assert settlement is not None
    assert settlement.cost_micro == 900_000
    assert settlement.redeemed_ts_ms is not None
    assert "smoke_settled" in _event_kinds(db)
    assert "smoke_redeemed" in _event_kinds(db)


def test_smoke_ttl_cancel_unconfirmed_falls_back_to_cancel_all(
    tmp_path: Path, db: Database
) -> None:
    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw.cancel_orders_result = CancelResult(
        canceled=(), not_canceled={"ord-1": "busy"}
    )
    result = _execute(
        settings,
        gw,
        gamma,
        db,
        hb,
        chain,
        clock,
        fill_timeout_s=1.0,
        poll_interval_s=1.0,
    )
    assert result.success is True
    assert result.status == "canceled_unfilled"
    assert result.canceled_remaining is True
    assert gw.cancel_calls == [["ord-1"]]
    assert gw.cancel_all_calls == 2
    kinds = _event_kinds(db)
    assert "smoke_cancel_failed" in kinds
    assert "smoke_ttl_cancel_all_fallback" in kinds
    rec = db.get_order("ord-1")
    assert rec is not None
    assert rec.status is OrderStatus.CANCELED
    assert rec.cancel_reason == "smoke_ttl_25s"


def test_smoke_ttl_cancel_failure_returns_cancel_failed_and_retries_in_finally(
    tmp_path: Path, db: Database
) -> None:
    class AlwaysFailCancelGateway(FakeGateway):
        async def cancel_orders(self, ids: list[str]) -> CancelResult:
            self.cancel_calls.append(list(ids))
            raise GatewayError("cancel down")

        async def cancel_all(self) -> CancelResult:
            self.cancel_all_calls += 1
            if self.cancel_all_calls >= 2:
                raise GatewayError("cancel all down")
            return self.cancel_all_result

    settings, _, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw = AlwaysFailCancelGateway()
    gw.books["DOGE-UP-TOKEN"] = BookSnapshot(
        "DOGE-UP-TOKEN", (), ((Decimal("0.50"), 5),)
    )
    gw.order_states["ord-1"] = make_open_order(
        "ord-1",
        token_id="DOGE-UP-TOKEN",
        price="0.45",
        matched="0",
        status="LIVE",
    )
    result = _execute(
        settings,
        gw,
        gamma,
        db,
        hb,
        chain,
        clock,
        fill_timeout_s=1.0,
        poll_interval_s=1.0,
    )
    assert result.success is False
    assert result.status == "cancel_failed"
    assert result.canceled_remaining is False
    assert result.order_id == "ord-1"
    assert "smoke bid cancel failed; order may still be live" in result.message
    assert gw.cancel_calls == [["ord-1"], ["ord-1"]]
    assert gw.cancel_all_calls == 3
    assert hb.stopped == 1
    kinds = _event_kinds(db)
    assert "smoke_cancel_failed" in kinds
    assert "smoke_cancel_all_failed" in kinds
    rec = db.get_order("ord-1")
    assert rec is not None
    assert rec.status is OrderStatus.OPEN


def test_smoke_race_fill_after_cancel_is_recorded(
    tmp_path: Path, db: Database
) -> None:
    class RacingFillGateway(FakeGateway):
        async def cancel_orders(self, ids: list[str]) -> CancelResult:
            result = await super().cancel_orders(ids)
            self.order_states["ord-1"] = make_open_order(
                "ord-1",
                token_id="DOGE-UP-TOKEN",
                price="0.45",
                matched="5",
                status="CANCELED",
            )
            return result

    settings, _, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw = RacingFillGateway()
    gw.books["DOGE-UP-TOKEN"] = BookSnapshot(
        "DOGE-UP-TOKEN", (), ((Decimal("0.50"), 5),)
    )
    gw.order_states["ord-1"] = make_open_order(
        "ord-1",
        token_id="DOGE-UP-TOKEN",
        price="0.45",
        matched="0",
        status="LIVE",
    )
    result = _execute(
        settings,
        gw,
        gamma,
        db,
        hb,
        chain,
        clock,
        fill_timeout_s=1.0,
        poll_interval_s=1.0,
        resolution_timeout_s=5.0,
    )
    assert result.success is True
    assert result.status == "settled"
    assert result.filled_shares == Decimal("5")
    assert result.canceled_remaining is True
    assert result.settlement_payout_micro == 5_000_000
    assert len(db.list_fills()) == 1
    assert db.list_fills()[0].shares == Decimal("5")
    rec = db.get_order("ord-1")
    assert rec is not None
    assert rec.status is OrderStatus.FILLED
    assert rec.cancel_reason is None


def test_smoke_invalid_numeric_state_after_cancel_is_ignored(
    tmp_path: Path, db: Database
) -> None:
    class BadAfterCancelGateway(FakeGateway):
        async def cancel_orders(self, ids: list[str]) -> CancelResult:
            result = await super().cancel_orders(ids)
            self.order_states["ord-1"] = replace(
                make_open_order(
                    "ord-1",
                    token_id="DOGE-UP-TOKEN",
                    price="0.45",
                    matched="0",
                    status="LIVE",
                ),
                size_matched="not-a-number",
            )
            return result

    settings, _, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw = BadAfterCancelGateway()
    gw.books["DOGE-UP-TOKEN"] = BookSnapshot(
        "DOGE-UP-TOKEN", (), ((Decimal("0.50"), 5),)
    )
    result = _execute(
        settings,
        gw,
        gamma,
        db,
        hb,
        chain,
        clock,
        fill_timeout_s=1.0,
        poll_interval_s=1.0,
    )
    assert result.success is True
    assert result.status == "canceled_unfilled"
    assert result.filled_shares == Decimal("0")
    assert db.list_fills() == []


def test_smoke_invalid_numeric_state_in_monitor_loop_is_ignored(
    tmp_path: Path, db: Database
) -> None:
    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw.order_states["ord-1"] = replace(
        make_open_order(
            "ord-1",
            token_id="DOGE-UP-TOKEN",
            price="0.45",
            matched="0",
            status="LIVE",
        ),
        size_matched="bad",
    )
    result = _execute(
        settings,
        gw,
        gamma,
        db,
        hb,
        chain,
        clock,
        fill_timeout_s=1.0,
        poll_interval_s=1.0,
    )
    assert result.success is True
    assert result.status == "canceled_unfilled"
    assert result.filled_shares == Decimal("0")
    assert db.list_fills() == []


def test_smoke_exchange_canceled_status_terminates(
    tmp_path: Path, db: Database
) -> None:
    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw.order_states["ord-1"] = make_open_order(
        "ord-1",
        token_id="DOGE-UP-TOKEN",
        price="0.45",
        matched="0",
        status="CANCELED",
    )
    result = _execute(settings, gw, gamma, db, hb, chain, clock)
    assert result.success is True
    assert result.status == "canceled_unfilled"
    assert result.canceled_remaining is False
    assert gw.cancel_calls == []
    rec = db.get_order("ord-1")
    assert rec is not None
    assert rec.status is OrderStatus.CANCELED
    assert rec.cancel_reason == "exchange_canceled"


def test_smoke_live_matched_full_terminates_and_settles(
    tmp_path: Path, db: Database
) -> None:
    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw.order_states["ord-1"] = make_open_order(
        "ord-1",
        token_id="DOGE-UP-TOKEN",
        price="0.45",
        matched="5",
        status="LIVE",
    )
    result = _execute(
        settings, gw, gamma, db, hb, chain, clock, resolution_timeout_s=5.0
    )
    assert result.success is True
    assert result.status == "settled"
    assert result.filled_shares == Decimal("5")
    assert result.settlement_payout_micro == 5_000_000
    assert result.redeemed_tx_hash == "0xtx"
    assert gw.cancel_calls == []
    rec = db.get_order("ord-1")
    assert rec is not None
    assert rec.status is OrderStatus.FILLED


def test_smoke_resolution_error_then_winner(
    tmp_path: Path, db: Database
) -> None:
    class SequencedGamma(FakeGamma):
        def __init__(self, sequence: list[Any]) -> None:
            super().__init__()
            self.sequence = list(sequence)

        async def fetch_outcome(self, asset: str, t_start: int) -> Any:
            self.fetch_calls.append((asset, t_start))
            value = self.sequence.pop(0) if self.sequence else None
            if isinstance(value, Exception):
                raise value
            return value

    settings, gw, _, hb, chain, clock = _setup(tmp_path, db)
    gamma = SequencedGamma([MalformedOutcomePrices("bad prices"), Side.UP])
    gamma.events[("DOGE", T0)] = gamma_event_dict("DOGE", T0)
    gw.order_states["ord-1"] = make_open_order(
        "ord-1",
        token_id="DOGE-UP-TOKEN",
        price="0.45",
        matched="5",
        status="MATCHED",
    )
    result = _execute(
        settings,
        gw,
        gamma,
        db,
        hb,
        chain,
        clock,
        resolution_timeout_s=5.0,
        poll_interval_s=1.0,
    )
    assert result.success is True
    assert result.status == "settled"
    assert len(gamma.fetch_calls) == 2
    assert "smoke_resolution_error" in _event_kinds(db)
    assert any(seconds == 1.0 for seconds in clock.sleeps)


def test_smoke_resolution_timeout(tmp_path: Path, db: Database) -> None:
    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    gamma.outcomes[("DOGE", T0)] = None
    gw.order_states["ord-1"] = make_open_order(
        "ord-1",
        token_id="DOGE-UP-TOKEN",
        price="0.45",
        matched="5",
        status="MATCHED",
    )
    result = _execute(
        settings,
        gw,
        gamma,
        db,
        hb,
        chain,
        clock,
        resolution_timeout_s=2.0,
        poll_interval_s=1.0,
    )
    assert result.success is False
    assert result.status == "resolution_timeout"
    assert result.filled_shares == Decimal("5")
    assert result.winning_side is None
    assert result.settlement_payout_micro is None
    assert "filled order but window resolution timed out" in result.message
    assert len(gamma.fetch_calls) >= 2
    assert chain.calls == []
    assert "smoke_settled" not in _event_kinds(db)


def test_smoke_redeem_failure(tmp_path: Path, db: Database) -> None:
    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    chain.error = RuntimeError("rpc down")
    gw.order_states["ord-1"] = make_open_order(
        "ord-1",
        token_id="DOGE-UP-TOKEN",
        price="0.45",
        matched="5",
        status="MATCHED",
    )
    result = _execute(
        settings, gw, gamma, db, hb, chain, clock, resolution_timeout_s=5.0
    )
    assert result.success is False
    assert result.status == "redeem_failed"
    assert result.filled_shares == Decimal("5")
    assert result.winning_side is Side.UP
    assert result.settlement_payout_micro == 5_000_000
    assert result.redeemed_tx_hash is None
    assert "settled but redemption failed: RuntimeError: rpc down" in (
        result.message
    )
    assert chain.calls == ["0x" + "cd" * 32]
    settlement = db.get_settlement_by_window(f"doge-updown-15m-{T0}")
    assert settlement is not None
    assert settlement.redeem_attempts == 1
    assert settlement.redeemed_ts_ms is None
    assert settlement.last_redeem_error == "RuntimeError: rpc down"
    kinds = _event_kinds(db)
    assert "smoke_redeem_failed" in kinds
    assert "smoke_settled" in kinds


def test_smoke_missing_condition_id_reports_redeem_failure(
    tmp_path: Path, db: Database
) -> None:
    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    event = deepcopy(gamma_event_dict("DOGE", T0))
    event["markets"][0]["conditionId"] = ""
    gamma.events[("DOGE", T0)] = event
    gw.order_states["ord-1"] = make_open_order(
        "ord-1",
        token_id="DOGE-UP-TOKEN",
        price="0.45",
        matched="5",
        status="MATCHED",
    )
    result = _execute(
        settings, gw, gamma, db, hb, chain, clock, resolution_timeout_s=5.0
    )
    assert result.success is False
    assert result.status == "redeem_failed"
    assert "missing condition_id or chain adapter" in result.message
    assert result.settlement_payout_micro == 5_000_000
    assert chain.calls == []
    settlement = db.get_settlement_by_window(f"doge-updown-15m-{T0}")
    assert settlement is not None
    assert settlement.condition_id == ""
    assert settlement.redeem_attempts == 0
    assert settlement.last_redeem_error is None


def test_smoke_owned_resources_are_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owned_gw = OwnedGateway()
    owned_gw.books["DOGE-UP-TOKEN"] = BookSnapshot(
        "DOGE-UP-TOKEN", (), ((Decimal("0.50"), 5),)
    )
    owned_gw.order_states["ord-1"] = make_open_order(
        "ord-1",
        token_id="DOGE-UP-TOKEN",
        price="0.45",
        matched="0",
        status="LIVE",
    )
    owned_gamma = OwnedGamma()
    owned_gamma.events[("DOGE", T0)] = gamma_event_dict("DOGE", T0)
    owned_gamma.outcomes[("DOGE", T0)] = Side.UP
    hb = FakeHeartbeat()
    chain = FakeChain()

    async def fake_create_gateway(settings: Any) -> Any:
        return owned_gw

    monkeypatch.setattr(smoke_test, "create_gateway", fake_create_gateway)
    monkeypatch.setattr(
        smoke_test, "AsyncGammaClient", lambda base_url: owned_gamma
    )
    monkeypatch.setattr(smoke_test, "Web3Chain", lambda rpc_url, key: chain)
    monkeypatch.setattr(smoke_test, "HeartbeatService", lambda gateway: hb)

    settings = make_settings(tmp_path)
    clock = FakeClock()
    result = asyncio.run(
        run_smoke_test(
            settings,
            gateway=None,
            gamma=None,
            db=None,
            chain=None,
            heartbeat=None,
            clock_ms=clock,
            sleep=clock.sleep,
            fill_timeout_s=1.0,
            poll_interval_s=1.0,
        )
    )
    assert result.success is True
    assert result.status == "canceled_unfilled"
    assert owned_gw.closed == 1
    assert owned_gamma.closed == 1
    assert hb.started == 1
    assert hb.stopped == 1
    assert settings.db_path.exists()


def test_smoke_records_markouts_after_fill(
    tmp_path: Path, db: Database
) -> None:
    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw.order_states["ord-1"] = make_open_order(
        "ord-1",
        token_id="DOGE-UP-TOKEN",
        price="0.45",
        matched="2",
        status="LIVE",
    )

    midpoint_calls: list[str] = []

    async def fake_midpoint(token_id: str) -> Decimal:
        midpoint_calls.append(token_id)
        return Decimal("0.46")

    gw.get_midpoint = fake_midpoint

    result = _execute(
        settings,
        gw,
        gamma,
        db,
        hb,
        chain,
        clock,
        fill_timeout_s=1.0,
        poll_interval_s=1.0,
        resolution_timeout_s=5.0,
    )
    assert result.success is True
    assert midpoint_calls == ["DOGE-UP-TOKEN", "DOGE-UP-TOKEN"]
    fills = db.list_fills()
    assert len(fills) == 1
    assert fills[0].markout_10s_mid == Decimal("0.46")
    assert fills[0].markout_30s_mid == Decimal("0.46")
    kinds = _event_kinds(db)
    assert "smoke_markout_10s" in kinds
    assert "smoke_markout_30s" in kinds
    assert "smoke_markout_unavailable" not in kinds


def test_smoke_markout_unavailable_records_event_and_exits(
    tmp_path: Path, db: Database
) -> None:
    settings, gw, gamma, hb, chain, clock = _setup(tmp_path, db)
    gw.order_states["ord-1"] = make_open_order(
        "ord-1",
        token_id="DOGE-UP-TOKEN",
        price="0.45",
        matched="2",
        status="LIVE",
    )

    async def failing_midpoint(token_id: str) -> Decimal:
        raise GatewayError("midpoint down")

    gw.get_midpoint = failing_midpoint
    result = _execute(
        settings,
        gw,
        gamma,
        db,
        hb,
        chain,
        clock,
        fill_timeout_s=1.0,
        poll_interval_s=1.0,
        resolution_timeout_s=5.0,
    )
    assert result.success is True
    fills = db.list_fills()
    assert len(fills) == 1
    assert fills[0].markout_10s_mid is None
    assert fills[0].markout_30s_mid is None
    kinds = _event_kinds(db)
    assert "smoke_markout_unavailable" in kinds
    assert "smoke_markout_10s" not in kinds
