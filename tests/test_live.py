from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.conftest import (
    T0,
    FakeGamma,
    FakeGateway,
    gamma_event_dict,
    make_settings,
)
from turbo_edge_live import live
from turbo_edge_live.config import ConfigError
from turbo_edge_live.db import Database
from turbo_edge_live.discovery import DiscoveryError
from turbo_edge_live.domain import ALLOWED_ASSETS
from turbo_edge_live.live import _cancel_task, _run_loop, run_live

NOW_MS = (T0 + 60) * 1000


class RecordingGateway(FakeGateway):
    def __init__(self, timeline: list[str] | None = None) -> None:
        super().__init__()
        self.timeline = timeline if timeline is not None else []
        self.closed = 0
        self.raise_on_close = False

    async def cancel_all(self) -> Any:
        self.timeline.append("gateway_cancel_all")
        return await super().cancel_all()

    async def aclose(self) -> None:
        self.closed += 1
        self.timeline.append("gateway_close")
        if self.raise_on_close:
            raise RuntimeError("gateway close failed")


class RecordingChain:
    def __init__(
        self,
        timeline: list[str] | None = None,
        *,
        balance: int = 100_000_000,
        error: Exception | None = None,
    ) -> None:
        self.timeline = timeline if timeline is not None else []
        self.balance = balance
        self.error = error
        self.calls = 0

    def pusd_balance(self) -> int:
        self.calls += 1
        self.timeline.append("chain_balance")
        if self.error is not None:
            raise self.error
        return self.balance


class EmptyGamma(FakeGamma):
    async def discover(self, asset: str, t_start: int, now_ms: int) -> Any:
        self.discover_calls.append((asset, t_start, now_ms))
        raise DiscoveryError("market unavailable")


class ClosingGamma(EmptyGamma):
    def __init__(self, timeline: list[str] | None = None) -> None:
        super().__init__()
        self.timeline = timeline if timeline is not None else []
        self.closed = 0

    async def aclose(self) -> None:
        self.closed += 1
        self.timeline.append("gamma_close")


def _install_fakes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    timeline: list[str] | None = None,
    gateway: Any | None = None,
    gamma: Any | None = None,
    chain: Any | None = None,
    seed_error: Exception | None = None,
    stop_error: Exception | None = None,
    fetch_error: Exception | None = None,
    fetch_value: Decimal = Decimal("0.1234"),
    capture_engine: bool = False,
) -> SimpleNamespace:
    events = timeline if timeline is not None else []
    gw = gateway if gateway is not None else RecordingGateway(events)
    if gamma is None:
        gamma = FakeGamma()
        for asset in ALLOWED_ASSETS:
            gamma.events[(asset, T0)] = gamma_event_dict(asset, T0)
    ch = chain if chain is not None else RecordingChain(events)

    heartbeat_instances: list[Any] = []

    class FakeHeartbeatService:
        def __init__(self, gateway_obj: Any) -> None:
            self.gateway = gateway_obj
            self.started = 0
            self.stopped = 0
            self.timeline = events
            heartbeat_instances.append(self)

        async def start(self, require_initial: bool = True) -> None:
            self.started += 1
            self.timeline.append("heartbeat_start")

        async def stop(self) -> None:
            self.stopped += 1
            self.timeline.append("heartbeat_stop")
            if stop_error is not None:
                raise stop_error

        def is_healthy(self, now_ms: int | None = None) -> bool:
            return True

    binance_instances: list[Any] = []

    class FakeBinanceFeed:
        def __init__(
            self,
            on_spot: Any,
            on_kline: Any,
            *,
            ws_url: str,
            rest_url: str,
        ) -> None:
            self.on_spot = on_spot
            self.on_kline = on_kline
            self.ws_url = ws_url
            self.rest_url = rest_url
            self.seed_calls: list[tuple[Any, int]] = []
            self.running = False
            self.stopped = False
            binance_instances.append(self)

        async def seed(self, engine: Any, now_ms: int) -> int:
            self.seed_calls.append((engine, now_ms))
            if seed_error is not None:
                raise seed_error
            return 0

        async def run(self) -> None:
            self.running = True
            try:
                await asyncio.Event().wait()
            finally:
                self.stopped = True

    polymarket_instances: list[Any] = []

    class FakePolymarketFeed:
        def __init__(
            self,
            token_provider: Any,
            *,
            on_book: Any,
            on_price_change: Any,
            on_tick_size_change: Any = None,
            ws_url: str = "",
        ) -> None:
            self.token_provider = token_provider
            self.on_book = on_book
            self.on_price_change = on_price_change
            self.on_tick_size_change = on_tick_size_change
            self.ws_url = ws_url
            self.running = False
            self.stopped = False
            polymarket_instances.append(self)

        async def run(self) -> None:
            self.running = True
            try:
                await asyncio.Event().wait()
            finally:
                self.stopped = True

    markout_instances: list[Any] = []

    class FakeMarkoutWorker:
        def __init__(self, db: Any, gateway_obj: Any, *, clock_ms: Any = None) -> None:
            self.db = db
            self.gateway = gateway_obj
            self.clock_ms = clock_ms
            self.started = False
            self.stopped = False
            self.interval_s: float | None = None
            markout_instances.append(self)

        async def run(self, stop_event: asyncio.Event, *, interval_s: float = 0.5) -> None:
            self.started = True
            self.interval_s = interval_s
            try:
                await stop_event.wait()
            finally:
                self.stopped = True

    redemption_instances: list[Any] = []

    class FakeRedemptionWorker:
        def __init__(self, db: Any, redeemer: Any, *, clock_ms: Any = None) -> None:
            self.db = db
            self.redeemer = redeemer
            self.clock_ms = clock_ms
            self.started = False
            self.stopped = False
            self.interval_s: float | None = None
            redemption_instances.append(self)

        async def run(self, stop_event: asyncio.Event, *, interval_s: float = 5.0) -> None:
            self.started = True
            self.interval_s = interval_s
            try:
                await stop_event.wait()
            finally:
                self.stopped = True

    fetch_calls: list[tuple[str, int, str]] = []

    async def fake_fetch_open_price(
        asset: str, t_start: int, *, base_url: str
    ) -> Decimal:
        fetch_calls.append((asset, int(t_start), base_url))
        if fetch_error is not None:
            raise fetch_error
        return fetch_value

    engine_instances: list[Any] = []
    if capture_engine:
        real_engine_cls = live.TradingEngine

        def capture_engine_factory(*args: Any, **kwargs: Any) -> Any:
            engine = real_engine_cls(*args, **kwargs)
            engine_instances.append(engine)
            return engine

        monkeypatch.setattr(live, "TradingEngine", capture_engine_factory)

    monkeypatch.setattr(live, "HeartbeatService", FakeHeartbeatService)
    monkeypatch.setattr(live, "BinanceFeed", FakeBinanceFeed)
    monkeypatch.setattr(live, "PolymarketFeed", FakePolymarketFeed)
    monkeypatch.setattr(live, "MarkoutWorker", FakeMarkoutWorker)
    monkeypatch.setattr(live, "RedemptionWorker", FakeRedemptionWorker)
    monkeypatch.setattr(live, "fetch_open_price", fake_fetch_open_price)

    settings = make_settings(tmp_path)
    return SimpleNamespace(
        timeline=events,
        gateway=gw,
        gamma=gamma,
        chain=ch,
        settings=settings,
        heartbeats=heartbeat_instances,
        binance_feeds=binance_instances,
        polymarket_feeds=polymarket_instances,
        markout_workers=markout_instances,
        redemption_workers=redemption_instances,
        fetch_calls=fetch_calls,
        engine_instances=engine_instances,
    )


def _assert_cancel_before_heartbeat_stop(timeline: list[str]) -> None:
    cancel_indices = [i for i, item in enumerate(timeline) if item == "gateway_cancel_all"]
    stop_indices = [i for i, item in enumerate(timeline) if item == "heartbeat_stop"]
    assert cancel_indices
    assert stop_indices
    assert cancel_indices[-1] < stop_indices[-1]


def test_live_helpers_run_loop_and_cancel_task() -> None:
    async def scenario() -> list[int]:
        await _cancel_task(None)

        async def pending() -> None:
            await asyncio.Event().wait()

        pending_task = asyncio.create_task(pending())
        await asyncio.sleep(0)
        await _cancel_task(pending_task)
        assert pending_task.cancelled()

        done_task = asyncio.create_task(asyncio.sleep(0, result=5))
        await done_task
        assert done_task.done()
        await _cancel_task(done_task)

        stop = asyncio.Event()
        calls: list[int] = []

        async def flaky_action() -> None:
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("loop action failed")
            stop.set()

        await asyncio.wait_for(_run_loop("test", 0.001, flaky_action, stop), 1.0)
        assert len(calls) == 2

        never_stop = asyncio.Event()
        cancelled_calls: list[int] = []

        async def wait_action() -> None:
            cancelled_calls.append(1)
            await asyncio.Event().wait()

        loop_task = asyncio.create_task(
            _run_loop("cancelled", 0.001, wait_action, never_stop)
        )
        await asyncio.sleep(0)
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task
        return cancelled_calls

    assert asyncio.run(scenario()) == [1]


def test_run_live_graceful_shutdown_cancels_orders_before_heartbeat_stop(
    tmp_path: Path,
    db: Database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes = _install_fakes(tmp_path, monkeypatch, capture_engine=True)

    async def scenario() -> dict[str, Any]:
        stop = asyncio.Event()

        async def driver() -> None:
            for _ in range(1000):
                if (
                    fakes.heartbeats
                    and fakes.heartbeats[0].started == 1
                    and fakes.gateway.balance_calls >= 1
                ):
                    break
                await asyncio.sleep(0.001)
            await asyncio.sleep(0.005)
            stop.set()

        driver_task = asyncio.create_task(driver())
        summary = await run_live(
            fakes.settings,
            stop_event=stop,
            gateway=fakes.gateway,
            gamma=fakes.gamma,
            db=db,
            chain=fakes.chain,
            clock_ms=lambda: NOW_MS,
        )
        await driver_task
        return summary

    summary = asyncio.run(scenario())
    assert summary["clean_shutdown"] is True
    assert summary["killswitch_latched"] is False
    assert summary["counts"]["windows"] == 3
    assert fakes.heartbeats[0].started == 1
    assert fakes.heartbeats[0].stopped == 1
    assert fakes.timeline.count("gateway_cancel_all") >= 2
    _assert_cancel_before_heartbeat_stop(fakes.timeline)
    assert fakes.binance_feeds[0].seed_calls
    assert fakes.binance_feeds[0].running is True
    assert fakes.binance_feeds[0].stopped is True
    assert fakes.polymarket_feeds[0].stopped is True
    assert fakes.markout_workers[0].started is True
    assert fakes.markout_workers[0].interval_s == 0.5
    assert fakes.redemption_workers[0].started is True
    assert fakes.redemption_workers[0].interval_s == 5.0
    assert len(fakes.fetch_calls) == 3
    assert {call[0] for call in fakes.fetch_calls} == set(ALLOWED_ASSETS)

    pm_feed = fakes.polymarket_feeds[0]
    tokens = pm_feed.token_provider()
    assert len(tokens) == 6
    assert callable(pm_feed.on_book)
    assert callable(pm_feed.on_price_change)
    engine = fakes.engine_instances[0]
    assert len(engine.windows) == 3
    assert engine.onchain_balance_provider() == 100_000_000

    # Future window strike lookups return None without touching the network.
    future_strike = asyncio.run(engine.strike_provider("DOGE", T0 + 900))
    assert future_strike is None

    events = db.recent_events(limit=50)
    cancel_reasons = [
        event["payload"].get("reason")
        for event in events
        if event["kind"] == "cancel_all_orders"
    ]
    assert "startup_reconcile_cancel_all" in cancel_reasons
    assert "graceful_shutdown" in cancel_reasons

    risk = db.get_risk_state()
    assert risk is not None
    assert risk.killswitch_latched is False


def test_run_live_stop_preset_own_resources_and_no_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeline: list[str] = []
    gw = RecordingGateway(timeline)
    gw.raise_on_close = True
    gamma = ClosingGamma(timeline)
    fakes = _install_fakes(
        tmp_path,
        monkeypatch,
        timeline=timeline,
        gateway=gw,
        gamma=gamma,
    )

    async def fake_create_gateway(settings: Any) -> Any:
        return gw

    monkeypatch.setattr(live, "create_gateway", fake_create_gateway)
    monkeypatch.setattr(live, "AsyncGammaClient", lambda base_url: gamma)
    monkeypatch.setattr(live, "Web3Chain", lambda rpc_url, key: fakes.chain)

    async def scenario() -> dict[str, Any]:
        stop = asyncio.Event()
        stop.set()
        return await run_live(
            fakes.settings,
            stop_event=stop,
            gateway=None,
            gamma=None,
            db=None,
            chain=None,
            clock_ms=lambda: NOW_MS,
        )

    summary = asyncio.run(scenario())
    assert summary["clean_shutdown"] is True
    assert summary["killswitch_latched"] is False
    assert summary["counts"]["windows"] == 0
    assert gw.closed == 1
    assert gamma.closed == 1
    assert fakes.heartbeats[0].started == 1
    assert fakes.heartbeats[0].stopped == 1
    _assert_cancel_before_heartbeat_stop(timeline)
    assert "gamma_close" in timeline
    assert fakes.settings.db_path.exists()
    check_db = Database(fakes.settings.db_path)
    try:
        assert check_db.get_risk_state() is None
    finally:
        check_db.close()


def test_run_live_seed_failure_cleans_up_and_suppresses_stop_error(
    tmp_path: Path,
    db: Database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes = _install_fakes(
        tmp_path,
        monkeypatch,
        seed_error=RuntimeError("seed boom"),
        stop_error=RuntimeError("heartbeat stop boom"),
    )

    async def scenario() -> None:
        await run_live(
            fakes.settings,
            gateway=fakes.gateway,
            gamma=fakes.gamma,
            db=db,
            chain=fakes.chain,
            clock_ms=lambda: NOW_MS,
        )

    with pytest.raises(RuntimeError, match="seed boom"):
        asyncio.run(scenario())

    assert fakes.heartbeats[0].started == 1
    assert fakes.heartbeats[0].stopped == 1
    assert fakes.timeline.count("gateway_cancel_all") == 2
    _assert_cancel_before_heartbeat_stop(fakes.timeline)
    events = db.recent_events(limit=20)
    cancel_reasons = [
        event["payload"].get("reason")
        for event in events
        if event["kind"] == "cancel_all_orders"
    ]
    assert cancel_reasons[0] == "abnormal_shutdown"


def test_run_live_startup_balance_failure_before_heartbeat(
    tmp_path: Path,
    db: Database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failing_chain = RecordingChain(error=RuntimeError("balance down"))
    fakes = _install_fakes(
        tmp_path,
        monkeypatch,
        chain=failing_chain,
    )

    async def scenario() -> None:
        await run_live(
            fakes.settings,
            gateway=fakes.gateway,
            gamma=fakes.gamma,
            db=db,
            chain=fakes.chain,
            clock_ms=lambda: NOW_MS,
        )

    with pytest.raises(RuntimeError, match="balance down"):
        asyncio.run(scenario())
    assert fakes.heartbeats == []
    assert "gateway_cancel_all" not in fakes.timeline


def test_run_live_external_cancellation_still_cancels_orders(
    tmp_path: Path,
    db: Database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes = _install_fakes(tmp_path, monkeypatch)

    async def scenario() -> bool:
        stop = asyncio.Event()
        task = asyncio.create_task(
            run_live(
                fakes.settings,
                stop_event=stop,
                gateway=fakes.gateway,
                gamma=fakes.gamma,
                db=db,
                chain=fakes.chain,
                clock_ms=lambda: NOW_MS,
            )
        )
        for _ in range(1000):
            if (
                fakes.heartbeats
                and fakes.heartbeats[0].started == 1
                and fakes.binance_feeds
                and fakes.binance_feeds[0].running
                and fakes.polymarket_feeds
                and fakes.polymarket_feeds[0].running
                and fakes.markout_workers
                and fakes.markout_workers[0].started
            ):
                break
            await asyncio.sleep(0.001)
        await asyncio.sleep(0.005)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return True
        return False

    assert asyncio.run(scenario()) is True
    assert fakes.heartbeats[0].started == 1
    assert fakes.heartbeats[0].stopped == 1
    assert fakes.binance_feeds[0].stopped is True
    assert fakes.polymarket_feeds[0].stopped is True
    assert fakes.timeline.count("gateway_cancel_all") >= 2
    _assert_cancel_before_heartbeat_stop(fakes.timeline)
    events = db.recent_events(limit=20)
    cancel_reasons = [
        event["payload"].get("reason")
        for event in events
        if event["kind"] == "cancel_all_orders"
    ]
    assert cancel_reasons[0] == "abnormal_shutdown"


def test_run_live_requires_trading_credentials(tmp_path: Path) -> None:
    settings = make_settings(
        tmp_path,
        private_key=None,
        clob_api_key=None,
        clob_api_secret=None,
        clob_passphrase=None,
        polygon_rpc_url=None,
    )
    with pytest.raises(ConfigError, match="missing required environment variable"):
        asyncio.run(run_live(settings))
