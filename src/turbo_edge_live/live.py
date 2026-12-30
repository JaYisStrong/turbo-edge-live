"""Live bot orchestration: feeds, heartbeat, workers, risk, and graceful shutdown."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import time
from collections.abc import Callable
from typing import Any

from turbo_edge_live.approvals import Web3Chain, configure_chain_funder
from turbo_edge_live.config import Settings
from turbo_edge_live.db import Database
from turbo_edge_live.discovery import AsyncGammaClient, window_bounds
from turbo_edge_live.engine import TradingEngine
from turbo_edge_live.feeds_binance import BinanceFeed, fetch_open_price
from turbo_edge_live.feeds_polymarket import PolymarketFeed
from turbo_edge_live.gateway import ClobGateway, create_gateway
from turbo_edge_live.heartbeat import HeartbeatService
from turbo_edge_live.markout import MarkoutWorker
from turbo_edge_live.redeem import FunderRedeemer
from turbo_edge_live.redemption import RedemptionWorker
from turbo_edge_live.session import session_state
from turbo_edge_live.telemetry import write_telemetry

log = logging.getLogger(__name__)

TICK_INTERVAL_SECONDS = 0.25
DISCOVERY_INTERVAL_SECONDS = 5.0
LIVE_ORDER_POLL_MS = 1_000
LIVE_RISK_INTERVAL_MS = 5_000
LIVE_SETTLEMENT_INTERVAL_MS = 5_000


async def _run_loop(name: str, interval_s: float, action: Callable[[], Any], stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            await action()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("%s loop error: %s: %s", name, type(exc).__name__, exc)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=interval_s)


async def _cancel_task(task: asyncio.Task[Any] | None) -> None:
    if task is None:
        return
    if not task.done():
        task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task


async def run_live(
    settings: Settings,
    *,
    stop_event: asyncio.Event | None = None,
    gateway: ClobGateway | Any | None = None,
    gamma: AsyncGammaClient | Any | None = None,
    db: Database | None = None,
    chain: Web3Chain | Any | None = None,
    clock_ms: Callable[[], int] | None = None,
    enable_signals: bool = True,
) -> dict[str, Any]:
    """Run the full production loop until SIGINT/SIGTERM/stop_event.

    On every exit path the heartbeat stays alive while all resting orders are
    canceled, then background workers/feeds are stopped and resources closed.
    """
    settings.require_trading_credentials()
    clock = clock_ms or (lambda: int(time.time() * 1000))
    own_db = db is None
    own_gateway = gateway is None
    own_gamma = gamma is None
    db_obj = db or Database(settings.db_path)
    gateway_obj = gateway or await create_gateway(settings)
    if own_gateway and hasattr(gateway_obj, "max_post_attempts"):
        gateway_obj.max_post_attempts = 1
    gamma_obj = gamma or AsyncGammaClient(base_url=settings.gamma_url)
    chain_obj = chain
    if chain_obj is None:
        chain_obj = Web3Chain(settings.require_rpc_url(), settings.require_private_key())
        if settings.funder_address:
            configure_chain_funder(
                chain_obj,
                funder_address=settings.require_funder_address(),
                signature_type=settings.signature_type,
            )
    redemption_target = chain_obj
    if (
        chain is None
        and settings.funder_address
        and settings.signature_type != 0
        and isinstance(chain_obj, Web3Chain)
    ):
        redemption_target = FunderRedeemer(settings)
    stop = stop_event or asyncio.Event()
    telemetry_path = settings.db_path.with_suffix(".telemetry.json")
    last_telemetry_ms = [0]
    heartbeat: HeartbeatService | None = None
    engine: TradingEngine | None = None
    tasks: list[asyncio.Task[Any]] = []
    exit_summary: dict[str, Any] = {"clean_shutdown": False}
    shutdown_reason = "abnormal_shutdown"

    try:
        chain_balance = await asyncio.to_thread(chain_obj.pusd_balance)
        db_obj.add_event(
            "live_startup_balance",
            {"onchain_pusd_micro": int(chain_balance), "session": session_state(clock()).reason},
            clock(),
        )

        async def strike_provider(asset: str, t_start: int) -> Any:
            now_sec = clock() // 1000
            if int(t_start) > now_sec:
                return None
            return await fetch_open_price(
                asset,
                int(t_start),
                base_url=settings.binance_rest_url,
            )

        heartbeat = HeartbeatService(gateway_obj)
        markout_worker = MarkoutWorker(db_obj, gateway_obj, clock_ms=clock)
        redemption_worker = RedemptionWorker(db_obj, redemption_target, clock_ms=clock)
        redemption_worker.retry_interval_ms = 30_000
        engine = TradingEngine(
            db_obj,
            gateway_obj,
            settings,
            gamma=gamma_obj,
            heartbeat=heartbeat,
            markout_worker=markout_worker,
            redemption_worker=redemption_worker,
            clock_ms=clock,
            strike_provider=strike_provider,
            onchain_balance_provider=chain_obj.pusd_balance,
            order_poll_interval_ms=LIVE_ORDER_POLL_MS,
            risk_interval_ms=LIVE_RISK_INTERVAL_MS,
            settlement_interval_ms=LIVE_SETTLEMENT_INTERVAL_MS,
        )
        engine.onchain_mismatch_threshold = 6

        # Arm heartbeats before any cancel/order traffic.
        await heartbeat.start(require_initial=True)
        await engine.startup(clock())

        binance_feed = BinanceFeed(
            engine.on_spot,
            engine.on_kline,
            ws_url=settings.binance_ws_url,
            rest_url=settings.binance_rest_url,
        )
        await binance_feed.seed(engine, clock())

        polymarket_feed = PolymarketFeed(
            lambda: engine.tracked_tokens(clock()),
            on_book=engine.on_book,
            on_price_change=engine.on_price_change,
            on_tick_size_change=engine.on_tick_size_change,
            ws_url=settings.clob_ws_url,
        )

        async def discover_action() -> None:
            now = clock()
            await engine.discover_windows(now, gamma=gamma_obj)
            now_sec = now // 1000
            current, _end = window_bounds(now_sec)
            if not engine.windows:
                log.info("no windows discovered yet for current epoch %s", current)

        async def tick_action() -> None:
            now = clock()
            await engine.tick(now)
            if now - last_telemetry_ms[0] >= 1_500:
                write_telemetry(
                    telemetry_path,
                    engine=engine,
                    heartbeat=heartbeat,
                    db=db_obj,
                    now_ms=now,
                )
                last_telemetry_ms[0] = now

        async def quote_guard_loop() -> None:
            while not stop.is_set():
                await engine.wait_guard_trigger(timeout_s=0.1)
                if stop.is_set():
                    return
                if engine.active_quotes:
                    try:
                        await engine.guard_open_quotes(clock())
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        log.warning("quote-guard loop error: %s: %s", type(exc).__name__, exc)

        # Initial discovery before starting feeds so token subscriptions exist.
        await discover_action()
        write_telemetry(
            telemetry_path,
            engine=engine,
            heartbeat=heartbeat,
            db=db_obj,
            now_ms=clock(),
        )
        tasks = [
            asyncio.create_task(binance_feed.run(), name="binance-feed"),
            asyncio.create_task(polymarket_feed.run(), name="polymarket-feed"),
            asyncio.create_task(quote_guard_loop(), name="quote-guard-loop"),
            asyncio.create_task(
                _run_loop("discovery", DISCOVERY_INTERVAL_SECONDS, discover_action, stop),
                name="discovery-loop",
            ),
            asyncio.create_task(
                _run_loop("engine-tick", TICK_INTERVAL_SECONDS, tick_action, stop),
                name="engine-loop",
            ),
            asyncio.create_task(
                markout_worker.run(stop, interval_s=0.5), name="markout-worker"
            ),
            asyncio.create_task(
                redemption_worker.run(stop, interval_s=5.0), name="redemption-worker"
            ),
        ]

        loop = asyncio.get_running_loop()
        previous_handlers: dict[int, Any] = {}
        if enable_signals:
            for sig in (signal.SIGINT, signal.SIGTERM):
                with contextlib.suppress(NotImplementedError, RuntimeError):  # pragma: no cover
                    previous_handlers[sig] = loop.add_signal_handler(sig, stop.set)
        try:
            await stop.wait()
        finally:
            for sig, handler in previous_handlers.items():
                with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
                    if handler is None:
                        loop.remove_signal_handler(sig)
                    else:
                        loop.add_signal_handler(sig, handler)

        shutdown_reason = "graceful_shutdown"
        risk_state = db_obj.get_risk_state()
        exit_summary = {
            "clean_shutdown": True,
            "counts": db_obj.summary_counts(),
            "killswitch_latched": bool(risk_state and risk_state.killswitch_latched),
        }
    finally:
        # Stop background loops first so they cannot place new orders.
        for task in tasks:
            if not task.done():
                task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        tasks.clear()
        # Cancel all resting orders while the heartbeat is still alive, on every
        # exit path (graceful, error, or task cancellation).
        if engine is not None:
            with contextlib.suppress(Exception):
                await engine.cancel_all_orders(shutdown_reason, clock())
            write_telemetry(
                telemetry_path,
                engine=engine,
                heartbeat=heartbeat,
                db=db_obj,
                now_ms=clock(),
                stopped=True,
            )
        if heartbeat is not None:
            try:
                await heartbeat.stop()
            except Exception as exc:
                log.warning("heartbeat stop failed during shutdown: %s", type(exc).__name__)
        if own_gateway and hasattr(gateway_obj, "aclose"):
            with contextlib.suppress(Exception):
                await gateway_obj.aclose()
        if own_gamma and hasattr(gamma_obj, "aclose"):
            with contextlib.suppress(Exception):
                await gamma_obj.aclose()
        if own_db:
            db_obj.close()
    return exit_summary


__all__ = ["run_live"]
