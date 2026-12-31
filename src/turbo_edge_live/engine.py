"""Core orchestration engine for the fair_value_maker and window_lock strategies."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from turbo_edge_live.adverse import (
    is_adverse_move,
    is_quote_expired,
)
from turbo_edge_live.config import (
    DEFAULT_FVM_TP_MAX_PRICE,
    DEFAULT_FVM_TP_RETURN_PCT,
    Settings,
)
from turbo_edge_live.db import (
    Database,
    is_fvm_tp_signal,
    strategy_from_signal_json,
)
from turbo_edge_live.discovery import (
    DiscoveryError,
    MalformedOutcomePrices,
    desired_windows,
    window_bounds,
    window_id_for,
)
from turbo_edge_live.domain import (
    ALLOWED_ASSETS,
    OrderPlan,
    OrderStatus,
    RiskDecision,
    SettlementRecord,
    Side,
    Stage,
    Strategy,
    Window,
)
from turbo_edge_live.gateway import (
    CancelResult,
    ClobGateway,
    GatewayError,
    OpenOrderView,
    OrderAttempt,
    OrderValidationError,
    Preflight,
    PreflightError,
)
from turbo_edge_live.heartbeat import HeartbeatService
from turbo_edge_live.markout import MarkoutWorker
from turbo_edge_live.money import CENT, floor_to_tick, order_cost_micro, shares_to_micro
from turbo_edge_live.orderbook import OrderBook
from turbo_edge_live.redemption import RedemptionWorker
from turbo_edge_live.risk import RiskManager
from turbo_edge_live.session import SessionState, session_state
from turbo_edge_live.strategy import (
    FAIR_VALUE_MIN_EDGE,
    SHARES,
    STAGE_LOCK_MS,
    StrategyInput,
    evaluate_fair_value_maker,
    evaluate_window_lock,
)
from turbo_edge_live.volatility import closes_to_sigma, normal_cdf, sigma_remaining

log = logging.getLogger(__name__)

BOOK_STALE_MS = 5_000
SPOT_STALE_MS = 5_000
MIN_LIVE_EDGE = Decimal("0.025")


def compute_fvm_tp_price(
    fill_price: Decimal,
    tick_size: Decimal,
    *,
    return_pct: Decimal = DEFAULT_FVM_TP_RETURN_PCT,
    max_price: Decimal = DEFAULT_FVM_TP_MAX_PRICE,
) -> Decimal:
    """Quantize the FVM take-profit target to a valid sub-$1 tick."""
    fill = Decimal(str(fill_price))
    tick = Decimal(str(tick_size))
    pct = Decimal(str(return_pct))
    cap_input = Decimal(str(max_price))
    if tick <= 0:
        raise ValueError("tick_size must be positive")
    if fill <= 0:
        raise ValueError("fill_price must be positive")
    target = fill * (Decimal("1") + pct)
    quantized = floor_to_tick(target, tick)
    cap = floor_to_tick(min(cap_input, Decimal("1") - tick), tick)
    if cap <= 0:
        return Decimal("0")
    return min(quantized, cap)


@dataclass(slots=True)
class ActiveQuote:
    db_order_id: str
    exchange_order_id: str | None
    client_order_id: str
    window_id: str
    asset: str
    token_id: str
    side: Side
    limit_price: Decimal
    shares: int | Decimal
    placed_ts_ms: int
    entry_spot_mid: Decimal | None
    filled_shares: Decimal = Decimal("0")
    filled_cost_micro: int = 0
    unknown: bool = False
    lookup_ids: tuple[str, ...] = ()
    cancel_reason_hint: str | None = None
    cancel_in_flight: bool = False
    strategy: Strategy = Strategy.FAIR_VALUE_MAKER
    stage: Stage = Stage.STAGE_EARLY
    is_tp_sell: bool = False
    tp_parent_order_id: str | None = None
    tp_open_orders: dict[str, Decimal] = field(default_factory=dict)
    tp_exit_recorded: bool = False


class TradingEngine:
    def __init__(
        self,
        db: Database,
        gateway: ClobGateway | Any,
        settings: Settings,
        *,
        gamma: Any | None = None,
        heartbeat: HeartbeatService | Any | None = None,
        markout_worker: MarkoutWorker | None = None,
        redemption_worker: RedemptionWorker | None = None,
        clock_ms: Callable[[], int] | None = None,
        strike_provider: Callable[[str, int], Awaitable[Decimal | None]] | None = None,
        onchain_balance_provider: Callable[[], int] | None = None,
        risk_manager: RiskManager | None = None,
        order_poll_interval_ms: int = 1_000,
        risk_interval_ms: int = 1_000,
        settlement_interval_ms: int = 5_000,
        window_lock_persist_ms: int = 15_000,
        onchain_mismatch_threshold: int = 1,
    ) -> None:
        self.db = db
        self.gateway = gateway
        self.settings = settings
        self.gamma = gamma
        self.heartbeat = heartbeat
        self.markout_worker = markout_worker
        self.redemption_worker = redemption_worker
        self.clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self.strike_provider = strike_provider
        self.onchain_balance_provider = onchain_balance_provider
        self.risk = risk_manager or RiskManager(settings.kill_distance_usdc_micro)
        self.min_liquid_micro = int(settings.min_liquid_usdc_micro)
        self.order_poll_interval_ms = int(order_poll_interval_ms)
        self.risk_interval_ms = int(risk_interval_ms)
        self.settlement_interval_ms = int(settlement_interval_ms)
        self.window_lock_persist_ms = max(0, int(window_lock_persist_ms))
        self.onchain_mismatch_threshold = max(1, int(onchain_mismatch_threshold))

        self.windows: dict[str, Window] = {}
        self.token_index: dict[str, tuple[str, Side]] = {}
        self.books: dict[tuple[str, Side], OrderBook] = {}
        self.book_ts_ms: dict[tuple[str, Side], int] = {}
        self.token_ticks: dict[str, Decimal] = {}
        self.spots: dict[str, Decimal] = {}
        self.spot_ts_ms: dict[str, int] = {}
        self.klines: dict[str, dict[int, Decimal]] = {asset: {} for asset in ALLOWED_ASSETS}
        self.active_quotes: dict[str, ActiveQuote] = {}
        self.latest_snapshot: Any | None = None
        self.latest_decision: RiskDecision | None = None
        self.last_risk_ok = True
        self._last_risk_ms: int | None = None
        self._last_poll_ms: int | None = None
        self._last_settlement_ms: int | None = None
        self._winddown_key: str | None = None
        self._entry_cooldown_until: dict[str, int] = {}
        self._asset_loss_cooldown_until: dict[str, int] = {}
        self._window_lock_signal_seen: dict[tuple[str, str, Side], int] = {}
        self._reconcile_mismatches: list[str] = []
        self._last_session: SessionState | None = None
        self._startup_done = False
        self._onchain_mismatch_streak = 0
        self._last_logged_spendable: int | None = None
        self._guard_event = asyncio.Event()
        self._guard_lock = asyncio.Lock()

    def _notify_guard(self) -> None:
        if self.active_quotes:
            self._guard_event.set()

    async def wait_guard_trigger(self, timeout_s: float = 0.1) -> None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._guard_event.wait(), timeout=timeout_s)
        self._guard_event.clear()

    # ------------------------------------------------------------ market data
    def register_window(self, window: Window, now_ms: int | None = None) -> Window:
        now = self.clock_ms() if now_ms is None else int(now_ms)
        stored = self.db.upsert_window(window, now)
        self.windows[stored.window_id] = stored
        self.token_index[stored.up_token_id] = (stored.window_id, Side.UP)
        self.token_index[stored.down_token_id] = (stored.window_id, Side.DOWN)
        for side in (Side.UP, Side.DOWN):
            key = (stored.window_id, side)
            self.books.setdefault(key, OrderBook())
            self.book_ts_ms.setdefault(key, 0)
        return stored

    def tracked_tokens(self, now_ms: int | None = None) -> list[str]:
        now = self.clock_ms() if now_ms is None else int(now_ms)
        tokens: list[str] = []
        for window in self.windows.values():
            if window.resolution_side is not None:
                continue
            if window.t_end_ms < now - 60_000:
                continue
            tokens.append(window.up_token_id)
            tokens.append(window.down_token_id)
        return tokens

    def _window_for_asset_active(self, asset: str, now_ms: int) -> Window | None:
        candidates = [
            w
            for w in self.windows.values()
            if w.asset == asset
            and w.resolution_side is None
            and w.t_start_ms <= now_ms < w.t_end_ms
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda w: w.t_start)

    def _window_for_token(self, token_id: str) -> tuple[Window, Side] | None:
        entry = self.token_index.get(str(token_id))
        if entry is None:
            return None
        window_id, side = entry
        window = self.windows.get(window_id)
        if window is None:
            return None
        return window, side

    def on_book(
        self,
        token_id: str,
        bids: Iterable[tuple[Decimal, int]] | dict[Decimal, int],
        asks: Iterable[tuple[Decimal, int]] | dict[Decimal, int],
        ts_ms: int,
    ) -> None:
        resolved = self._window_for_token(token_id)
        if resolved is None:
            return
        window, side = resolved
        key = (window.window_id, side)
        book = self.books.setdefault(key, OrderBook())
        book.set_snapshot(list(bids) if not isinstance(bids, dict) else bids, list(asks) if not isinstance(asks, dict) else asks)
        self.book_ts_ms[key] = int(ts_ms)
        self._notify_guard()

    def on_price_change(
        self, token_id: str, book_side: str, price: Decimal, size: int, ts_ms: int
    ) -> None:
        resolved = self._window_for_token(token_id)
        if resolved is None:
            return
        window, side = resolved
        key = (window.window_id, side)
        book = self.books.setdefault(key, OrderBook())
        book.set_level(book_side, Decimal(price), int(size))
        self.book_ts_ms[key] = int(ts_ms)
        self._notify_guard()

    def on_tick_size_change(self, token_id: str, tick_size: Decimal, ts_ms: int) -> None:
        _ = ts_ms
        if str(token_id) in self.token_index and tick_size > 0:
            self.token_ticks[str(token_id)] = Decimal(tick_size)

    def on_spot(self, asset: str, ts_ms: int, bid: Decimal, ask: Decimal) -> None:
        if asset not in ALLOWED_ASSETS:
            return
        if bid <= 0 or ask <= 0 or ask < bid:
            return
        self.spots[asset] = (Decimal(bid) + Decimal(ask)) / 2
        self.spot_ts_ms[asset] = int(ts_ms)
        self._notify_guard()

    def seed_klines(
        self, asset: str, entries: Iterable[tuple[int, Decimal, Decimal]]
    ) -> None:
        if asset not in ALLOWED_ASSETS:
            return
        table = self.klines.setdefault(asset, {})
        for open_time_sec, _open_price, close_price in entries:
            if close_price > 0:
                table[int(open_time_sec)] = Decimal(close_price)

    def on_kline(
        self,
        asset: str,
        open_time_sec: int,
        ts_ms: int,
        open_price: Decimal,
        close_price: Decimal,
    ) -> None:
        _ = ts_ms, open_price
        if asset not in ALLOWED_ASSETS or close_price <= 0:
            return
        self.klines.setdefault(asset, {})[int(open_time_sec)] = Decimal(close_price)

    def sigma_1m(self, asset: str) -> float | None:
        table = self.klines.get(asset)
        if not table:
            return None
        closes = [float(table[key]) for key in sorted(table)][-200:]
        return closes_to_sigma(closes)

    def _book_fresh(self, window_id: str, side: Side, now_ms: int) -> bool:
        ts = self.book_ts_ms.get((window_id, side), 0)
        return now_ms - ts <= BOOK_STALE_MS and ts > 0

    def _spot_fresh(self, asset: str, now_ms: int) -> bool:
        ts = self.spot_ts_ms.get(asset, 0)
        return ts > 0 and now_ms - ts <= SPOT_STALE_MS

    def _book_for(self, window_id: str, side: Side) -> OrderBook:
        return self.books.setdefault((window_id, side), OrderBook())

    # ------------------------------------------------------------- discovery
    async def ensure_window_strike(self, window: Window, now_ms: int) -> Decimal | None:
        if window.open_strike is not None and window.open_strike > 0:
            return window.open_strike
        if self.strike_provider is None:
            return None
        try:
            strike = await self.strike_provider(window.asset, window.t_start)
        except Exception as exc:
            log.warning("open strike provider failed for %s: %s", window.window_id, type(exc).__name__)
            return None
        if strike is None or strike <= 0:
            return None
        value = Decimal(strike)
        window.open_strike = value
        self.db.set_window_strike(window.window_id, value, now_ms)
        return value

    async def discover_windows(
        self, now_ms: int, *, gamma: Any | None = None, assets: Iterable[str] = ALLOWED_ASSETS
    ) -> int:
        client = gamma or self.gamma
        if client is None:
            return 0
        now_sec = int(now_ms) // 1000
        desired = desired_windows(now_sec)
        registered = 0
        for asset in assets:
            if asset not in ALLOWED_ASSETS:
                continue
            for t_start, prefetch_at in desired:
                if now_sec < prefetch_at:
                    continue
                # Current window is always eligible; next only inside prefetch window.
                if t_start > now_sec and now_sec < t_start - 60:
                    continue
                try:
                    window = await client.discover(asset, t_start, now_ms)
                except DiscoveryError as exc:
                    log.debug("discovery unavailable for %s: %s", asset, exc)
                    continue
                except Exception as exc:
                    log.warning("discovery error for %s: %s", asset, type(exc).__name__)
                    continue
                stored = self.register_window(window, now_ms)
                await self.ensure_window_strike(stored, now_ms)
                registered += 1
        return registered

    # ------------------------------------------------------------- fill/order
    def _release_tp_parent_tracking(self, quote: ActiveQuote) -> None:
        parent_id = quote.tp_parent_order_id
        if not parent_id:
            return
        parent = self.active_quotes.get(parent_id)
        if parent is not None:
            parent.tp_open_orders.pop(quote.db_order_id, None)

    async def _maybe_place_fvm_tp(self, quote: ActiveQuote, now_ms: int) -> None:
        if not self.settings.fvm_tp_enabled:
            return
        if quote.is_tp_sell or quote.strategy is not Strategy.FAIR_VALUE_MAKER:
            return
        db_strategy = self.db.order_strategy(quote.db_order_id)
        if db_strategy is not None and db_strategy != Strategy.FAIR_VALUE_MAKER.value:
            return
        record = self.db.get_order(quote.db_order_id)
        if record is not None and (
            strategy_from_signal_json(record.signal_json) == Strategy.WINDOW_LOCK.value
        ):
            return
        if quote.filled_shares <= 0:
            return
        window = self.windows.get(quote.window_id) or self.db.get_window(quote.window_id)
        if window is None:
            return
        remaining_ms = window.t_end_ms - now_ms
        if remaining_ms <= int(self.settings.fvm_tp_cutoff_remaining_ms):
            return
        covered = sum(quote.tp_open_orders.values(), Decimal("0"))
        tp_shares = Decimal(quote.filled_shares) - covered
        if tp_shares <= 0:
            return
        try:
            preflight = await self.gateway.preflight(quote.token_id)
        except Exception as exc:
            self.db.add_event(
                "fvm_tp_preflight_failed",
                {
                    "order_id": quote.db_order_id,
                    "token_id": quote.token_id,
                    "error": f"{type(exc).__name__}: {exc}",
                },
                now_ms,
            )
            return
        self.token_ticks[quote.token_id] = preflight.tick_size
        try:
            tp_price = compute_fvm_tp_price(
                quote.limit_price,
                preflight.tick_size,
                return_pct=self.settings.fvm_tp_return_pct,
                max_price=self.settings.fvm_tp_max_price,
            )
        except Exception as exc:
            self.db.add_event(
                "fvm_tp_pricing_failed",
                {
                    "order_id": quote.db_order_id,
                    "error": f"{type(exc).__name__}: {exc}",
                },
                now_ms,
            )
            return
        fill_price = Decimal(quote.limit_price)
        if tp_price <= fill_price or tp_price <= 0 or tp_price >= Decimal("1"):
            return
        best_bid = self._book_for(quote.window_id, quote.side).best_bid()
        if best_bid is not None and tp_price <= best_bid:
            self.db.add_event(
                "fvm_tp_skipped",
                {
                    "order_id": quote.db_order_id,
                    "reason": "would_cross_best_bid",
                    "best_bid": str(best_bid),
                    "tp_price": str(tp_price),
                },
                now_ms,
            )
            return
        try:
            attempt: OrderAttempt = await self.gateway.place_post_only_sell(
                token_id=quote.token_id,
                price=tp_price,
                shares=tp_shares,
                best_bid=best_bid,
                preflight=preflight,
                post_only=True,
            )
        except (OrderValidationError, GatewayError) as exc:
            self.db.add_event(
                "fvm_tp_validation_failed",
                {
                    "order_id": quote.db_order_id,
                    "token_id": quote.token_id,
                    "tp_price": str(tp_price),
                    "shares": str(tp_shares),
                    "error": str(exc),
                },
                now_ms,
            )
            return
        except Exception as exc:
            self.db.add_event(
                "fvm_tp_submit_error",
                {
                    "order_id": quote.db_order_id,
                    "token_id": quote.token_id,
                    "error": f"{type(exc).__name__}: {exc}",
                },
                now_ms,
            )
            return

        tp_signal = {
            "strategy": Strategy.FAIR_VALUE_MAKER.value,
            "stage": quote.stage.value,
            "fvm_tp": True,
            "action": "SELL",
            "parent_order_id": quote.db_order_id,
            "side": quote.side.value,
            "fill_price": str(fill_price),
            "tp_price": str(tp_price),
            "return_pct": str(self.settings.fvm_tp_return_pct),
            "max_price": str(self.settings.fvm_tp_max_price),
        }
        signal_json = json.dumps(tp_signal, default=str, separators=(",", ":"))
        if attempt.status == "accepted" and attempt.order_id:
            tp_order_id = str(attempt.order_id)
            self.db.insert_order(
                order_id=tp_order_id,
                client_order_id=attempt.client_order_id,
                exchange_order_id=tp_order_id,
                window_id=quote.window_id,
                asset=quote.asset,
                token_id=quote.token_id,
                side=quote.side,
                limit_price=tp_price,
                shares=tp_shares,
                status=OrderStatus.OPEN,
                placed_ts_ms=now_ms,
                entry_spot_mid=quote.entry_spot_mid,
                signal_json=signal_json,
                now_ms=now_ms,
                strategy=Strategy.FAIR_VALUE_MAKER.value,
                stage=quote.stage.value,
                allow_non_five=True,
            )
            self.active_quotes[tp_order_id] = ActiveQuote(
                db_order_id=tp_order_id,
                exchange_order_id=tp_order_id,
                client_order_id=attempt.client_order_id,
                window_id=quote.window_id,
                asset=quote.asset,
                token_id=quote.token_id,
                side=quote.side,
                limit_price=tp_price,
                shares=tp_shares,
                placed_ts_ms=now_ms,
                entry_spot_mid=quote.entry_spot_mid,
                strategy=Strategy.FAIR_VALUE_MAKER,
                stage=quote.stage,
                is_tp_sell=True,
                tp_parent_order_id=quote.db_order_id,
            )
            quote.tp_open_orders[tp_order_id] = tp_shares
            self.db.add_event(
                "fvm_tp_placed",
                {
                    "order_id": tp_order_id,
                    "parent_order_id": quote.db_order_id,
                    "window_id": quote.window_id,
                    "asset": quote.asset,
                    "side": quote.side.value,
                    "token_id": quote.token_id,
                    "fill_price": str(fill_price),
                    "tp_price": str(tp_price),
                    "price": str(tp_price),
                    "shares": str(tp_shares),
                    "filled_shares": str(quote.filled_shares),
                    "return_pct": str(self.settings.fvm_tp_return_pct),
                    "max_price": str(self.settings.fvm_tp_max_price),
                    "remaining_ms": remaining_ms,
                    "post_only": True,
                    "tick_size": str(preflight.tick_size),
                    "strategy": Strategy.FAIR_VALUE_MAKER.value,
                },
                now_ms,
            )
            self._notify_guard()
        elif attempt.status == "rejected":
            reject_id = attempt.client_order_id
            reject_reason = f"{attempt.code}: {attempt.reason}"
            self.db.insert_order(
                order_id=reject_id,
                client_order_id=attempt.client_order_id,
                exchange_order_id=None,
                window_id=quote.window_id,
                asset=quote.asset,
                token_id=quote.token_id,
                side=quote.side,
                limit_price=tp_price,
                shares=tp_shares,
                status=OrderStatus.REJECTED,
                placed_ts_ms=now_ms,
                entry_spot_mid=quote.entry_spot_mid,
                signal_json=signal_json,
                now_ms=now_ms,
                reject_reason=reject_reason,
                strategy=Strategy.FAIR_VALUE_MAKER.value,
                stage=quote.stage.value,
                allow_non_five=True,
            )
            self.db.add_event(
                "fvm_tp_rejected",
                {
                    "order_id": reject_id,
                    "parent_order_id": quote.db_order_id,
                    "window_id": quote.window_id,
                    "asset": quote.asset,
                    "side": quote.side.value,
                    "code": attempt.code,
                    "reason": attempt.reason,
                },
                now_ms,
            )
        else:
            unknown_id = attempt.client_order_id
            self.db.insert_order(
                order_id=unknown_id,
                client_order_id=attempt.client_order_id,
                exchange_order_id=None,
                window_id=quote.window_id,
                asset=quote.asset,
                token_id=quote.token_id,
                side=quote.side,
                limit_price=tp_price,
                shares=tp_shares,
                status=OrderStatus.UNKNOWN,
                placed_ts_ms=now_ms,
                entry_spot_mid=quote.entry_spot_mid,
                signal_json=signal_json,
                now_ms=now_ms,
                strategy=Strategy.FAIR_VALUE_MAKER.value,
                stage=quote.stage.value,
                allow_non_five=True,
            )
            self.active_quotes[unknown_id] = ActiveQuote(
                db_order_id=unknown_id,
                exchange_order_id=None,
                client_order_id=attempt.client_order_id,
                window_id=quote.window_id,
                asset=quote.asset,
                token_id=quote.token_id,
                side=quote.side,
                limit_price=tp_price,
                shares=tp_shares,
                placed_ts_ms=now_ms,
                entry_spot_mid=quote.entry_spot_mid,
                unknown=True,
                lookup_ids=attempt.candidate_order_ids,
                strategy=Strategy.FAIR_VALUE_MAKER,
                stage=quote.stage,
                is_tp_sell=True,
                tp_parent_order_id=quote.db_order_id,
            )
            quote.tp_open_orders[unknown_id] = tp_shares
            self.db.add_event(
                "fvm_tp_submission_unknown",
                {
                    "order_id": unknown_id,
                    "parent_order_id": quote.db_order_id,
                    "candidate_order_ids": list(attempt.candidate_order_ids),
                    "reason": attempt.reason,
                    "post_attempts": attempt.post_attempts,
                },
                now_ms,
            )
            self._reconcile_mismatches.append(f"ambiguous_tp_submission:{unknown_id}")

    async def _complete_tp_exit(self, quote: ActiveQuote, now_ms: int) -> None:
        if quote.tp_exit_recorded:
            return
        quote.tp_exit_recorded = True
        proceeds_micro = int(quote.filled_cost_micro)
        positions = self.db.active_positions_for_window(quote.window_id)
        position = next(
            (
                p
                for p in positions
                if p.token_id == quote.token_id and p.side is quote.side
            ),
            None,
        )
        self._release_tp_parent_tracking(quote)
        if position is None:
            self.db.add_event(
                "fvm_tp_filled",
                {
                    "order_id": quote.db_order_id,
                    "parent_order_id": quote.tp_parent_order_id,
                    "window_id": quote.window_id,
                    "asset": quote.asset,
                    "side": quote.side.value,
                    "tp_price": str(quote.limit_price),
                    "shares": str(quote.filled_shares),
                    "proceeds_micro": proceeds_micro,
                    "buy_cost_micro": None,
                    "realized_pnl_micro": proceeds_micro,
                    "position_closed": False,
                },
                now_ms,
            )
            return
        cost_micro = int(position.cost_micro)
        realized_pnl = proceeds_micro - cost_micro
        window = self.windows.get(quote.window_id) or self.db.get_window(quote.window_id)
        condition_id = window.condition_id if window is not None else ""
        settlement = self.db.record_tp_exit_settlement(
            position_id=position.id,
            window_id=quote.window_id,
            asset=quote.asset,
            winning_side=quote.side,
            payout_micro=proceeds_micro,
            cost_micro=cost_micro,
            settled_ts_ms=now_ms,
            condition_id=condition_id,
        )
        strategy = Strategy.FAIR_VALUE_MAKER.value
        breaker_before = self.db.get_strategy_breaker(strategy)
        was_halted = bool(breaker_before and breaker_before["halted"])
        updated = self.db.record_strategy_outcome(
            strategy, won=(realized_pnl > 0), now_ms=now_ms
        )
        if not was_halted and int(updated["halted"]) == 1:
            self.db.add_event(
                "strategy_halted",
                {
                    "strategy": strategy,
                    "consecutive_losses": updated["consecutive_losses"],
                    "halt_reason": updated["halt_reason"],
                    "window_id": quote.window_id,
                    "asset": quote.asset,
                    "realized_pnl_micro": realized_pnl,
                },
                now_ms,
            )
        self.db.set_order_status(
            quote.db_order_id,
            OrderStatus.FILLED,
            now_ms,
            exchange_order_id=quote.exchange_order_id,
        )
        self.db.add_event(
            "fvm_tp_filled",
            {
                "order_id": quote.db_order_id,
                "parent_order_id": quote.tp_parent_order_id,
                "window_id": quote.window_id,
                "asset": quote.asset,
                "side": quote.side.value,
                "token_id": quote.token_id,
                "tp_price": str(quote.limit_price),
                "shares": str(quote.filled_shares),
                "proceeds_micro": proceeds_micro,
                "buy_cost_micro": cost_micro,
                "realized_pnl_micro": realized_pnl,
                "settlement_id": settlement.id,
                "position_closed": True,
                "strategy": strategy,
                "breaker_consecutive_losses": updated["consecutive_losses"],
            },
            now_ms,
        )
        await self.reconcile_risk(now_ms, settlement_completed=True)

    async def _update_fill_from_cumulative(
        self, quote: ActiveQuote, new_cumulative: Decimal, now_ms: int
    ) -> None:
        if new_cumulative < quote.filled_shares:
            self._reconcile_mismatches.append(
                f"order_fill_regression:{quote.db_order_id}:{new_cumulative}<{quote.filled_shares}"
            )
            return
        if new_cumulative > Decimal(quote.shares):
            self._reconcile_mismatches.append(
                f"order_overfill:{quote.db_order_id}:{new_cumulative}>{quote.shares}"
            )
            new_cumulative = Decimal(quote.shares)
        if new_cumulative <= quote.filled_shares:
            return
        delta = new_cumulative - quote.filled_shares
        notional = order_cost_micro(delta, quote.limit_price)
        if quote.is_tp_sell:
            quote.filled_shares = new_cumulative
            quote.filled_cost_micro += notional
            self.db.update_order_fill(
                quote.db_order_id, quote.filled_shares, quote.filled_cost_micro, now_ms
            )
            if new_cumulative >= Decimal(quote.shares):
                await self._complete_tp_exit(quote, now_ms)
            else:
                self.db.add_event(
                    "fvm_tp_partial_fill",
                    {
                        "order_id": quote.db_order_id,
                        "parent_order_id": quote.tp_parent_order_id,
                        "window_id": quote.window_id,
                        "asset": quote.asset,
                        "side": quote.side.value,
                        "price": str(quote.limit_price),
                        "shares": str(delta),
                        "cumulative_shares": str(new_cumulative),
                        "proceeds_micro": notional,
                    },
                    now_ms,
                )
            return
        self.db.insert_fill(
            order_id=quote.db_order_id,
            window_id=quote.window_id,
            asset=quote.asset,
            side=quote.side,
            token_id=quote.token_id,
            price=quote.limit_price,
            shares=delta,
            notional_micro=notional,
            filled_ts_ms=now_ms,
        )
        self.db.add_position_fill(
            window_id=quote.window_id,
            asset=quote.asset,
            token_id=quote.token_id,
            side=quote.side,
            shares=delta,
            cost_micro=notional,
            ts_ms=now_ms,
        )
        quote.filled_shares = new_cumulative
        quote.filled_cost_micro += notional
        self.db.update_order_fill(
            quote.db_order_id, quote.filled_shares, quote.filled_cost_micro, now_ms
        )
        self.db.add_event(
            "fill",
            {
                "order_id": quote.db_order_id,
                "window_id": quote.window_id,
                "asset": quote.asset,
                "side": quote.side.value,
                "price": str(quote.limit_price),
                "shares": str(delta),
                "cumulative_shares": str(new_cumulative),
                "notional_micro": notional,
            },
            now_ms,
        )
        await self._maybe_place_fvm_tp(quote, now_ms)

    async def _finalize_quote(
        self,
        quote: ActiveQuote,
        status: OrderStatus,
        now_ms: int,
        *,
        reason: str | None = None,
    ) -> None:
        if quote.is_tp_sell and status is OrderStatus.FILLED and not quote.tp_exit_recorded:
            await self._complete_tp_exit(quote, now_ms)
        self.db.set_order_status(
            quote.db_order_id,
            status,
            now_ms,
            cancel_reason=reason if status is OrderStatus.CANCELED else None,
            reject_reason=reason if status is OrderStatus.REJECTED else None,
            exchange_order_id=quote.exchange_order_id,
        )
        if quote.is_tp_sell:
            event_kind = {
                OrderStatus.FILLED: "order_filled",
                OrderStatus.CANCELED: "fvm_tp_canceled",
                OrderStatus.REJECTED: "fvm_tp_rejected",
            }.get(status, "order_terminal")
        else:
            event_kind = {
                OrderStatus.FILLED: "order_filled",
                OrderStatus.CANCELED: "order_canceled",
                OrderStatus.REJECTED: "order_rejected",
            }.get(status, "order_terminal")
        payload: dict[str, Any] = {
            "order_id": quote.db_order_id,
            "exchange_order_id": quote.exchange_order_id,
            "window_id": quote.window_id,
            "asset": quote.asset,
            "status": status.value,
            "filled_shares": str(quote.filled_shares),
            "reason": reason,
        }
        if quote.is_tp_sell:
            payload.update(
                {
                    "fvm_tp": True,
                    "action": "SELL",
                    "parent_order_id": quote.tp_parent_order_id,
                    "tp_price": str(quote.limit_price),
                }
            )
        self.db.add_event(event_kind, payload, now_ms)
        self.active_quotes.pop(quote.db_order_id, None)
        if quote.is_tp_sell:
            self._release_tp_parent_tracking(quote)

    async def _apply_order_state(
        self,
        quote: ActiveQuote,
        state: OpenOrderView,
        now_ms: int,
        *,
        reason_override: str | None = None,
    ) -> None:
        try:
            cumulative = Decimal(state.size_matched)
        except Exception:
            cumulative = quote.filled_shares
        await self._update_fill_from_cumulative(quote, cumulative, now_ms)
        status = state.status.upper()
        terminal_cancel = {
            "CANCELED",
            "CANCELLED",
            "INVALID",
            "EXPIRED",
            "CANCELED_MARKET_RESOLVED",
            "CANCELLED_MARKET_RESOLVED",
        }
        terminal_fill = {"MATCHED", "FILLED", "FILLED_FULLY"}
        if status in terminal_cancel:
            await self._finalize_quote(
                quote,
                OrderStatus.CANCELED,
                now_ms,
                reason=reason_override or quote.cancel_reason_hint or f"exchange_{status.lower()}",
            )
        elif status in terminal_fill:
            if quote.filled_shares >= Decimal(quote.shares):
                await self._finalize_quote(
                    quote, OrderStatus.FILLED, now_ms, reason=reason_override
                )
            else:
                await self._finalize_quote(
                    quote,
                    OrderStatus.CANCELED,
                    now_ms,
                    reason=reason_override or f"exchange_{status.lower()}_partial",
                )

    async def _lookup_unknown_quote(self, quote: ActiveQuote, now_ms: int) -> bool:
        for candidate in quote.lookup_ids:
            try:
                state = await self.gateway.get_order(candidate)
            except Exception as exc:
                log.warning("lookup unknown order %s failed: %s", candidate, type(exc).__name__)
                return False
            if state is None:
                continue
            quote.exchange_order_id = state.order_id
            quote.unknown = False
            self.db.set_order_status(
                quote.db_order_id,
                OrderStatus.OPEN,
                now_ms,
                exchange_order_id=state.order_id,
            )
            self.db.add_event(
                "unknown_order_reconciled",
                {
                    "order_id": quote.db_order_id,
                    "exchange_order_id": state.order_id,
                    "status": state.status,
                },
                now_ms,
            )
            await self._apply_order_state(quote, state, now_ms)
            return True
        return False

    async def _refresh_quote_with_get_order(
        self, quote: ActiveQuote, now_ms: int, *, after_cancel_reason: str | None = None
    ) -> bool:
        if quote.unknown:
            return await self._lookup_unknown_quote(quote, now_ms)
        ref = quote.exchange_order_id or quote.db_order_id
        try:
            state = await self.gateway.get_order(ref)
        except Exception as exc:
            log.warning("get_order failed for %s: %s", ref, type(exc).__name__)
            self._reconcile_mismatches.append(f"order_lookup_failed:{ref}:{type(exc).__name__}")
            return False
        if state is None:
            if after_cancel_reason is not None:
                await self._finalize_quote(quote, OrderStatus.CANCELED, now_ms, reason=after_cancel_reason)
                return True
            self._reconcile_mismatches.append(f"order_missing_on_exchange:{ref}")
            await self._finalize_quote(
                quote, OrderStatus.CANCELED, now_ms, reason="exchange_order_not_found"
            )
            return True
        if after_cancel_reason is not None:
            cumulative = state.size_matched
            await self._update_fill_from_cumulative(quote, Decimal(cumulative), now_ms)
            if quote.filled_shares >= Decimal(quote.shares):
                await self._finalize_quote(quote, OrderStatus.FILLED, now_ms, reason=after_cancel_reason)
            else:
                await self._finalize_quote(quote, OrderStatus.CANCELED, now_ms, reason=after_cancel_reason)
            return True
        await self._apply_order_state(quote, state, now_ms)
        return True

    async def refresh_orders(self, now_ms: int) -> int:
        """Reconcile tracked orders against exchange open orders and terminal lookups."""
        self._last_poll_ms = now_ms
        if not self.active_quotes:
            return 0
        try:
            open_orders = await self.gateway.list_open_orders()
        except Exception as exc:
            log.warning("list_open_orders failed: %s", type(exc).__name__)
            self._reconcile_mismatches.append(f"list_open_orders_failed:{type(exc).__name__}")
            return 0
        by_id: dict[str, OpenOrderView] = {order.order_id: order for order in open_orders}
        updated = 0
        for quote in list(self.active_quotes.values()):
            if quote.db_order_id not in self.active_quotes or quote.cancel_in_flight:
                continue
            if quote.unknown:
                if quote.lookup_ids:
                    for candidate in quote.lookup_ids:
                        if candidate in by_id:
                            state = by_id[candidate]
                            quote.exchange_order_id = state.order_id
                            quote.unknown = False
                            self.db.set_order_status(
                                quote.db_order_id,
                                OrderStatus.OPEN,
                                now_ms,
                                exchange_order_id=state.order_id,
                            )
                            await self._apply_order_state(quote, state, now_ms)
                            updated += 1
                            break
                    else:
                        await self._lookup_unknown_quote(quote, now_ms)
                continue
            ref = quote.exchange_order_id or quote.db_order_id
            if ref in by_id:
                await self._apply_order_state(quote, by_id[ref], now_ms)
                updated += 1
            else:
                if await self._refresh_quote_with_get_order(quote, now_ms):
                    updated += 1
                # short delay only if polling caused network work
        return updated

    async def guard_open_quotes(self, now_ms: int) -> int:
        """Cancel immediately on >=2.5 bps adverse move, edge decay (<2.5c), cross-book inversion, or 6s TTL."""
        async with self._guard_lock:
            return await self._guard_open_quotes_locked(now_ms)

    async def _guard_open_quotes_locked(self, now_ms: int) -> int:
        to_cancel: list[tuple[ActiveQuote, str]] = []
        for quote in list(self.active_quotes.values()):
            if quote.unknown:
                continue
            if quote.is_tp_sell:
                window = self.windows.get(quote.window_id) or self.db.get_window(quote.window_id)
                if (
                    window is not None
                    and window.t_end_ms - now_ms
                    <= int(self.settings.fvm_tp_cutoff_remaining_ms)
                ):
                    reason = "fvm_tp_cutoff"
                    quote.cancel_reason_hint = reason
                    to_cancel.append((quote, reason))
                continue
            reason: str | None = None
            ttl_ms = 25_000 if quote.strategy is Strategy.FAIR_VALUE_MAKER else 0
            if ttl_ms > 0 and is_quote_expired(quote.placed_ts_ms, now_ms, ttl_ms):
                reason = "quote_ttl_25s"
            else:
                window = self.windows.get(quote.window_id) or self.db.get_window(quote.window_id)
                if window is not None and now_ms >= window.t_end_ms:
                    reason = "window_ended"
                else:
                    opp_side = Side.DOWN if quote.side is Side.UP else Side.UP
                    opp_book = self.books.get((quote.window_id, opp_side))
                    opp_ask = opp_book.best_ask() if opp_book is not None else None
                    current_spot = self.spots.get(quote.asset)
                    if opp_ask is not None and quote.limit_price > Decimal("1") - opp_ask:
                        reason = "cross_book_inversion"
                    elif is_adverse_move(quote.side, quote.entry_spot_mid, current_spot):
                        reason = "adverse_selection_2_5bps"
                    elif window is not None and current_spot is not None and current_spot > 0:
                        s0 = window.open_strike
                        sigma_1m = self.sigma_1m(quote.asset)
                        tau_sec = (window.t_end_ms - now_ms) / 1000.0
                        sigma_rem = sigma_remaining(sigma_1m, tau_sec)
                        if (
                            s0 is not None
                            and s0 > 0
                            and sigma_rem is not None
                            and sigma_rem > 0
                        ):
                            ratio = float(current_spot / s0)
                            if ratio > 0:
                                x = math.log(ratio)
                                p_model = normal_cdf(quote.side.direction * x / sigma_rem)
                                if Decimal(str(p_model)) - quote.limit_price < MIN_LIVE_EDGE:
                                    reason = "edge_decayed"
            if reason is not None:
                quote.cancel_reason_hint = reason
                to_cancel.append((quote, reason))
        if not to_cancel:
            return 0
        return await self._cancel_quote_batch(to_cancel, now_ms)

    async def _cancel_quote_batch(
        self, items: list[tuple[ActiveQuote, str]], now_ms: int
    ) -> int:
        known = [(q, r) for q, r in items if not q.unknown]
        unknown = [(q, r) for q, r in items if q.unknown]
        for q, _reason in unknown:
            await self._lookup_unknown_quote(q, now_ms)
        if not known:
            return 0
        refs = [q.exchange_order_id or q.db_order_id for q, _ in known]
        for quote, _ in known:
            quote.cancel_in_flight = True
        try:
            try:
                result: CancelResult = await self.gateway.cancel_orders(refs)
            except Exception as exc:
                log.warning("cancel_orders failed: %s", type(exc).__name__)
                self.db.add_event(
                    "cancel_orders_failed",
                    {"order_ids": refs, "error": f"{type(exc).__name__}: {exc}"},
                    now_ms,
                )
                return 0
            canceled_set = set(result.canceled)
            not_canceled = set(result.not_canceled)
            count = 0
            for quote, reason in known:
                if quote.db_order_id not in self.active_quotes:
                    continue
                ref = quote.exchange_order_id or quote.db_order_id
                if ref in canceled_set:
                    await self._refresh_quote_with_get_order(
                        quote, now_ms, after_cancel_reason=reason
                    )
                    if not quote.is_tp_sell:
                        self.db.add_event(
                            "quote_canceled",
                            {
                                "order_id": quote.db_order_id,
                                "exchange_order_id": quote.exchange_order_id,
                                "asset": quote.asset,
                                "reason": reason,
                            },
                            now_ms,
                        )
                    count += 1
                elif ref in not_canceled:
                    await self._refresh_quote_with_get_order(quote, now_ms)
                else:
                    # Unknown cancellation response membership: check final state.
                    await self._refresh_quote_with_get_order(quote, now_ms)
            return count
        finally:
            for quote, _ in known:
                quote.cancel_in_flight = False

    async def cancel_all_orders(self, reason: str, now_ms: int) -> CancelResult:
        """Cancel all resting exchange orders, capturing late fills and updating DB."""
        try:
            result = await self.gateway.cancel_all()
        except Exception as exc:
            self.db.add_event(
                "cancel_all_failed",
                {"reason": reason, "error": f"{type(exc).__name__}: {exc}"},
                now_ms,
            )
            return CancelResult(canceled=(), not_canceled={})
        tracked = list(self.active_quotes.values())
        for quote in tracked:
            if quote.db_order_id not in self.active_quotes:
                continue
            if quote.unknown:
                await self._lookup_unknown_quote(quote, now_ms)
                if quote.unknown:
                    continue
            await self._refresh_quote_with_get_order(quote, now_ms, after_cancel_reason=reason)
        # Mark known working DB rows that were not tracked in-memory as canceled.
        tracked_ids = {q.db_order_id for q in tracked}
        for record in self.db.list_working_orders():
            if record.order_id in tracked_ids:
                continue
            if record.status is OrderStatus.UNKNOWN:
                continue
            self.db.set_order_status(
                record.order_id, OrderStatus.CANCELED, now_ms, cancel_reason=reason
            )
            if is_fvm_tp_signal(record.signal_json):
                self.db.add_event(
                    "fvm_tp_canceled",
                    {
                        "order_id": record.order_id,
                        "exchange_order_id": record.exchange_order_id,
                        "window_id": record.window_id,
                        "asset": record.asset,
                        "filled_shares": str(record.filled_shares),
                        "reason": reason,
                        "fvm_tp": True,
                        "action": "SELL",
                    },
                    now_ms,
                )
        self.db.add_event(
            "cancel_all_orders",
            {
                "reason": reason,
                "canceled_count": len(result.canceled),
                "not_canceled": result.not_canceled,
            },
            now_ms,
        )
        return result

    # ------------------------------------------------------------ settlement
    def _window_strategy(self, window_id: str) -> str:
        orders = self.db.orders_for_window(window_id)
        filled = [order for order in orders if order.status is OrderStatus.FILLED] or orders
        for order in reversed(filled):
            if strategy_from_signal_json(order.signal_json) == Strategy.WINDOW_LOCK.value:
                return Strategy.WINDOW_LOCK.value
        return Strategy.FAIR_VALUE_MAKER.value

    async def settle_window(
        self, window: Window, winning_side: Side, now_ms: int
    ) -> SettlementRecord | None:
        existing = self.db.get_settlement_by_window(window.window_id)
        if existing is not None:
            return existing
        self.db.resolve_window(window.window_id, winning_side, now_ms)
        window.resolution_side = winning_side
        window.resolved_ts = now_ms
        positions = self.db.active_positions_for_window(window.window_id)
        if not positions:
            await self.reconcile_risk(now_ms, settlement_completed=True)
            return None
        payouts: dict[int, int] = {}
        for position in positions:
            if position.side is winning_side:
                payouts[position.id] = shares_to_micro(position.shares)
            else:
                payouts[position.id] = 0
        payout_total = sum(payouts.values())
        cost_total = sum(p.cost_micro for p in positions)
        self.db.close_positions_for_window(window.window_id, payouts, now_ms)
        settlement = self.db.insert_settlement(
            window_id=window.window_id,
            asset=window.asset,
            winning_side=winning_side,
            payout_micro=payout_total,
            cost_micro=cost_total,
            settled_ts_ms=now_ms,
            condition_id=window.condition_id,
        )
        self.db.add_event(
            "window_settled",
            {
                "window_id": window.window_id,
                "asset": window.asset,
                "winning_side": winning_side.value,
                "payout_micro": payout_total,
                "cost_micro": cost_total,
                "realized_pnl_micro": payout_total - cost_total,
                "settlement_id": settlement.id,
            },
            now_ms,
        )
        strategy = self._window_strategy(window.window_id)
        if strategy == Strategy.WINDOW_LOCK.value and payout_total == 0:
            self._asset_loss_cooldown_until[window.asset] = now_ms + 1_800_000
        breaker_before = self.db.get_strategy_breaker(strategy)
        was_halted = bool(breaker_before and breaker_before["halted"])
        updated = self.db.record_strategy_outcome(
            strategy, won=(payout_total > cost_total), now_ms=now_ms
        )
        if not was_halted and updated["halted"] == 1:
            self.db.add_event(
                "strategy_halted",
                {
                    "strategy": strategy,
                    "consecutive_losses": updated["consecutive_losses"],
                    "halt_reason": updated["halt_reason"],
                    "window_id": window.window_id,
                    "asset": window.asset,
                    "payout_micro": payout_total,
                    "cost_micro": cost_total,
                    "realized_pnl_micro": payout_total - cost_total,
                },
                now_ms,
            )
        await self.reconcile_risk(now_ms, settlement_completed=True)
        return settlement

    async def process_settlements(self, now_ms: int) -> int:
        self._last_settlement_ms = now_ms
        if self.gamma is None:
            return 0
        settled = 0
        for window in self.db.windows_needing_settlement(now_ms):
            try:
                winning_side = await self.gamma.fetch_outcome(window.asset, window.t_start)
            except MalformedOutcomePrices as exc:
                self.db.add_event(
                    "resolution_malformed",
                    {"window_id": window.window_id, "error": str(exc)},
                    now_ms,
                )
                continue
            except DiscoveryError as exc:
                self.db.add_event(
                    "resolution_unavailable",
                    {"window_id": window.window_id, "error": str(exc)},
                    now_ms,
                )
                continue
            except Exception as exc:
                log.warning("settlement lookup failed for %s: %s", window.window_id, type(exc).__name__)
                continue
            if winning_side is None:
                continue
            result = await self.settle_window(window, winning_side, now_ms)
            if result is not None:
                settled += 1
        return settled

    # ------------------------------------------------------------------ risk
    async def reconcile_risk(
        self,
        now_ms: int,
        *,
        settlement_completed: bool = False,
        mismatch_reasons: Iterable[str] = (),
    ) -> RiskDecision | None:
        self._last_risk_ms = now_ms
        pre_tracked_ids = {
            str(record.exchange_order_id or record.order_id)
            for record in self.db.list_working_orders()
        } | {
            str(q.exchange_order_id or q.db_order_id)
            for q in self.active_quotes.values()
        }
        try:
            balance = await self.gateway.get_balance_allowance()
            open_orders = await self.gateway.list_open_orders()
        except Exception as exc:
            self.last_risk_ok = False
            self.db.add_event(
                "risk_reconciliation_error",
                {"error": f"{type(exc).__name__}: {exc}"},
                now_ms,
            )
            return None
        reserve = sum(
            order_cost_micro(order.remaining_shares, order.price)
            for order in open_orders
            if order.side.upper() == "BUY" and order.remaining_shares > 0
        )
        raw_balance = balance.balance_micro
        spendable = max(0, raw_balance - reserve)
        reasons = [str(x) for x in mismatch_reasons]
        if raw_balance < reserve:
            reasons.append(
                f"open_order_reserve_exceeds_balance: reserve={reserve} balance={raw_balance}"
            )

        if self.onchain_balance_provider is not None:
            try:
                onchain = int(await asyncio.to_thread(self.onchain_balance_provider))
            except Exception as exc:
                self.last_risk_ok = False
                self.db.add_event(
                    "onchain_balance_read_error",
                    {"error": f"{type(exc).__name__}: {exc}"},
                    now_ms,
                )
                return None
            if onchain != raw_balance:
                self._onchain_mismatch_streak += 1
                if self._onchain_mismatch_streak >= self.onchain_mismatch_threshold:
                    reasons.append(
                        f"onchain_pusd_balance_mismatch: onchain={onchain} clob={raw_balance}"
                    )
                else:
                    self.db.add_event(
                        "onchain_balance_sync_lag",
                        {
                            "onchain": onchain,
                            "clob": raw_balance,
                            "streak": self._onchain_mismatch_streak,
                            "threshold": self.onchain_mismatch_threshold,
                        },
                        now_ms,
                    )
                    if onchain > raw_balance:
                        spendable = max(0, onchain - reserve)
            else:
                self._onchain_mismatch_streak = 0

        db_working = self.db.list_working_orders()
        db_working_ids = {
            str(record.exchange_order_id or record.order_id) for record in db_working
        }
        active_exchange_ids = {
            str(q.exchange_order_id or q.db_order_id)
            for q in self.active_quotes.values()
            if not q.unknown
        }
        exchange_open_ids = {str(o.order_id) for o in open_orders}
        untracked = exchange_open_ids - db_working_ids - active_exchange_ids - pre_tracked_ids
        if untracked:
            reasons.append("untracked_open_orders:" + ",".join(sorted(untracked)))
        missing_db_orders = {
            str(record.exchange_order_id or record.order_id)
            for record in db_working
            if record.status in (OrderStatus.OPEN, OrderStatus.CANCEL_PENDING)
        } - exchange_open_ids
        # Orders represented by active quotes may be transitioning (just filled/placed);
        # only flag DB working orders with no in-memory tracker and no exchange presence.
        missing_db_orders -= {str(q.db_order_id) for q in self.active_quotes.values()}
        missing_db_orders -= {
            str(q.exchange_order_id)
            for q in self.active_quotes.values()
            if q.exchange_order_id
        }
        if missing_db_orders:
            reasons.append("tracked_orders_missing_on_exchange:" + ",".join(sorted(missing_db_orders)))

        try:
            exchange_positions = await self.gateway.get_positions()
        except Exception as exc:
            self.last_risk_ok = False
            self.db.add_event(
                "risk_positions_error",
                {"error": f"{type(exc).__name__}: {exc}"},
                now_ms,
            )
            return None
        db_active = self.db.active_positions()
        db_active_by_token = {p.token_id: p for p in db_active}
        db_settled_tokens = self.db.settled_token_ids()
        for pos in exchange_positions:
            if pos.current_size <= 0 or pos.redeemable:
                continue
            status = (pos.status or "").upper()
            if status in ("REDEEMABLE", "CLOSED", "REDEEMABLE_LOST"):
                continue
            if pos.token_id in db_settled_tokens:
                continue
            recorded = db_active_by_token.get(pos.token_id)
            if recorded is None:
                reasons.append(
                    f"untracked_exchange_position:{pos.token_id}:size={pos.current_size}"
                )
            elif abs(recorded.shares - pos.current_size) > Decimal("0.000001"):
                reasons.append(
                    f"position_size_mismatch:{pos.token_id}:"
                    f"db={recorded.shares}:exchange={pos.current_size}"
                )

        if self._reconcile_mismatches:
            reasons.extend(self._reconcile_mismatches)
            self._reconcile_mismatches.clear()

        # Reconcile any leftover in-memory mismatches only after next refresh; they are
        # included above once.

        from turbo_edge_live.domain import EquitySnapshot

        snapshot = EquitySnapshot(
            spendable_pusd_micro=spendable,
            open_order_collateral_micro=reserve,
            active_position_cost_micro=self.db.active_position_cost_micro(),
            unredeemed_winning_payouts_micro=self.db.unredeemed_winning_payouts_micro(),
        )
        decision = self.risk.evaluate(
            self.db,
            snapshot,
            now_ms,
            settlement_completed=settlement_completed,
            mismatch_reasons=reasons,
        )
        self.latest_snapshot = snapshot
        self.latest_decision = decision
        self.last_risk_ok = True
        if self._last_logged_spendable != spendable:
            self._last_logged_spendable = spendable
            self.db.add_event(
                "risk_snapshot",
                {
                    "spendable_pusd_micro": spendable,
                    "open_order_collateral_micro": reserve,
                    "total_equity_micro": snapshot.total_equity_micro,
                },
                now_ms,
            )
        if decision.cancel_all or (
            decision.killswitch_latched
            and (self.active_quotes or self.db.list_working_orders())
        ):
            await self.cancel_all_orders(
                f"killswitch: {decision.reason or 'latched'}", now_ms
            )
        return decision

    # --------------------------------------------------------------- entries
    def _ensure_local_windows_loaded(self) -> None:
        if self.windows:
            return
        for window in self.db.list_windows(limit=500):
            self.windows[window.window_id] = window
            self.token_index[window.up_token_id] = (window.window_id, Side.UP)
            self.token_index[window.down_token_id] = (window.window_id, Side.DOWN)
            for side in (Side.UP, Side.DOWN):
                self.books.setdefault((window.window_id, side), OrderBook())
                self.book_ts_ms.setdefault((window.window_id, side), 0)

    def _strategy_halted(self, strategy: Strategy) -> bool:
        breaker = self.db.get_strategy_breaker(strategy.value)
        return bool(breaker and breaker["halted"])

    async def _entry_price_after_preflight(
        self, plan: OrderPlan, preflight: Preflight, favored_ask: Decimal
    ) -> Decimal | None:
        limit = floor_to_tick(plan.limit_price, preflight.tick_size)
        if limit <= 0:
            return None
        if plan.strategy is Strategy.WINDOW_LOCK:
            if limit != favored_ask:
                return None
            return limit
        if limit >= favored_ask:
            return None
        p_model = Decimal(str(plan.snapshot.get("p_model", "0")))
        if p_model - limit < FAIR_VALUE_MIN_EDGE:
            return None
        return limit

    async def place_entries(self, now_ms: int) -> int:
        session = session_state(now_ms)
        if not session.entries_allowed:
            return 0
        risk_state = self.db.get_risk_state()
        if risk_state is not None and risk_state.killswitch_latched:
            return 0
        if self.heartbeat is None or not self.heartbeat.is_healthy(now_ms):
            return 0
        if not self.last_risk_ok:
            return 0
        fvm_enabled = bool(self.settings.fvm_enabled)
        fvm_halted = self._strategy_halted(Strategy.FAIR_VALUE_MAKER)
        lock_halted = self._strategy_halted(Strategy.WINDOW_LOCK)
        fvm_blocked = not fvm_enabled or fvm_halted
        if fvm_blocked and lock_halted:
            return 0
        self._ensure_local_windows_loaded()
        slots = set(self.db.exposure_slots())
        if len(slots) >= 3:
            return 0
        placed = 0
        lock_valid_assets: set[str] = set()
        precomputed_lock_plans: dict[str, OrderPlan] = {}
        ordered_assets: list[str] = list(ALLOWED_ASSETS)
        lock_prescan_done = False
        max_concurrent_lock = int(self.settings.window_lock_max_concurrent)
        lock_capacity_left = max(
            0, max_concurrent_lock - self.db.count_open_window_lock()
        )
        if lock_capacity_left > 0 and not lock_halted:
            lock_prescan_done = True
            btc_fresh_spot = self.spots.get("BTC")
            if btc_fresh_spot is not None and not self._spot_fresh("BTC", now_ms):
                btc_fresh_spot = None
            btc_window = self._window_for_asset_active("BTC", now_ms)
            btc_s0 = btc_window.open_strike if btc_window is not None else None
            if (
                btc_fresh_spot is not None
                and btc_window is not None
                and btc_s0 is None
            ):
                btc_s0 = await self.ensure_window_strike(btc_window, now_ms)
            btc_move: Decimal | None = None
            if btc_fresh_spot is not None and btc_s0 is not None and btc_s0 > 0:
                btc_move = (btc_fresh_spot - btc_s0) / btc_s0
            seen_signals: dict[tuple[str, str, Side], int] = {}
            lock_candidates: list[
                tuple[Decimal, Decimal, str, Window, OrderPlan, Decimal]
            ] = []
            for asset in ALLOWED_ASSETS:
                if asset in slots:
                    continue
                if now_ms < self._entry_cooldown_until.get(asset, 0):
                    continue
                if now_ms < self._asset_loss_cooldown_until.get(asset, 0):
                    continue
                window = self._window_for_asset_active(asset, now_ms)
                if window is None:
                    continue
                if now_ms - window.t_start_ms < STAGE_LOCK_MS[0]:
                    continue
                if self.db.window_has_trade(asset, window.window_id):
                    continue
                spot = self.spots.get(asset)
                if spot is None or not self._spot_fresh(asset, now_ms):
                    continue
                if not (
                    self._book_fresh(window.window_id, Side.UP, now_ms)
                    and self._book_fresh(window.window_id, Side.DOWN, now_ms)
                ):
                    continue
                up_book = self._book_for(window.window_id, Side.UP)
                down_book = self._book_for(window.window_id, Side.DOWN)
                if not up_book.is_two_sided() or not down_book.is_two_sided():
                    continue
                strike = await self.ensure_window_strike(window, now_ms)
                if strike is None:
                    continue
                strategy_input = StrategyInput(
                    asset=asset,
                    window=window,
                    now_ms=now_ms,
                    spot_mid=spot,
                    s0=strike,
                    books={Side.UP: up_book, Side.DOWN: down_book},
                    sigma_1m=self.sigma_1m(asset),
                    ticks={
                        Side.UP: self.token_ticks.get(window.up_token_id, CENT),
                        Side.DOWN: self.token_ticks.get(
                            window.down_token_id, CENT
                        ),
                    },
                )
                plan = evaluate_window_lock(
                    strategy_input,
                    max_ask=self.settings.window_lock_max_ask,
                    shares=int(self.settings.window_lock_shares),
                )
                if plan is None:
                    continue
                lock_valid_assets.add(asset)
                if not (
                    plan.strategy is Strategy.WINDOW_LOCK
                    and plan.stage is Stage.STAGE_LOCK
                    and plan.shares == int(self.settings.window_lock_shares)
                ):
                    continue
                key = (window.window_id, asset, plan.side)
                first_seen = self._window_lock_signal_seen.get(key, now_ms)
                seen_signals[key] = first_seen
                if now_ms - first_seen < self.window_lock_persist_ms:
                    continue
                if asset != "BTC" and btc_move is not None:
                    if plan.side is Side.UP and btc_move < Decimal("-0.0003"):
                        continue
                    if plan.side is Side.DOWN and btc_move > Decimal("0.0003"):
                        continue
                net_edge = Decimal(str(plan.snapshot.get("net_edge", "0")))
                z_score = Decimal(str(plan.snapshot.get("z", "0")))
                lock_candidates.append(
                    (net_edge, z_score, asset, window, plan, spot)
                )
            self._window_lock_signal_seen = seen_signals
            lock_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for _, _, asset, _, plan, _ in lock_candidates:
                precomputed_lock_plans[asset] = plan
            ranked_assets = [item[2] for item in lock_candidates]
            ordered_assets = ranked_assets + [
                asset for asset in ALLOWED_ASSETS if asset not in lock_valid_assets
            ]
        else:
            self._window_lock_signal_seen.clear()
        for asset in ordered_assets:
            if len(slots) >= 3:
                break
            if asset in slots:
                continue
            cooldown = self._entry_cooldown_until.get(asset, 0)
            if now_ms < cooldown:
                continue
            if now_ms < self._asset_loss_cooldown_until.get(asset, 0):
                continue
            window = self._window_for_asset_active(asset, now_ms)
            if window is None:
                continue
            if self.db.window_has_trade(asset, window.window_id):
                continue
            spot = self.spots.get(asset)
            if spot is None or not self._spot_fresh(asset, now_ms):
                continue
            if not (
                self._book_fresh(window.window_id, Side.UP, now_ms)
                and self._book_fresh(window.window_id, Side.DOWN, now_ms)
            ):
                continue
            up_book = self._book_for(window.window_id, Side.UP)
            down_book = self._book_for(window.window_id, Side.DOWN)
            if not up_book.is_two_sided() or not down_book.is_two_sided():
                continue
            strike = await self.ensure_window_strike(window, now_ms)
            if strike is None:
                continue
            sigma = self.sigma_1m(asset)
            ticks = {
                Side.UP: self.token_ticks.get(window.up_token_id, CENT),
                Side.DOWN: self.token_ticks.get(window.down_token_id, CENT),
            }
            strategy_input = StrategyInput(
                asset=asset,
                window=window,
                now_ms=now_ms,
                spot_mid=spot,
                s0=strike,
                books={Side.UP: up_book, Side.DOWN: down_book},
                sigma_1m=sigma,
                ticks=ticks,
            )
            elapsed_ms = now_ms - window.t_start_ms
            plan: OrderPlan | None = None
            if lock_prescan_done:
                if (
                    asset in precomputed_lock_plans
                    and self.db.count_open_window_lock() < max_concurrent_lock
                ):
                    plan = precomputed_lock_plans[asset]
            elif (
                elapsed_ms >= STAGE_LOCK_MS[0]
                and not lock_halted
                and self.db.count_open_window_lock() < max_concurrent_lock
            ):
                plan = evaluate_window_lock(
                    strategy_input,
                    max_ask=self.settings.window_lock_max_ask,
                    shares=int(self.settings.window_lock_shares),
                )
            if (
                plan is None
                and not fvm_blocked
                and asset not in lock_valid_assets
            ):
                plan = evaluate_fair_value_maker(strategy_input)
            if plan is None:
                continue
            valid_fvm = (
                plan.strategy is Strategy.FAIR_VALUE_MAKER
                and plan.stage is Stage.STAGE_EARLY
            )
            valid_lock = (
                plan.strategy is Strategy.WINDOW_LOCK and plan.stage is Stage.STAGE_LOCK
            )
            if valid_fvm:
                expected_shares = SHARES
            elif valid_lock:
                expected_shares = int(self.settings.window_lock_shares)
            else:
                continue
            if plan.shares != expected_shares:
                continue
            order_shares = int(plan.shares)
            side = plan.side
            token_id = window.token_for(side)
            favored_ask = Decimal(str(plan.snapshot["favored_ask"]))
            pf_res, bal_res, open_res = await asyncio.gather(
                self.gateway.preflight(token_id),
                self.gateway.get_balance_allowance(),
                self.gateway.list_open_orders(),
                return_exceptions=True,
            )
            if isinstance(pf_res, BaseException):
                if isinstance(pf_res, (PreflightError, GatewayError)):
                    self.db.add_event(
                        "entry_preflight_failed",
                        {"asset": asset, "window_id": window.window_id, "error": str(pf_res)},
                        now_ms,
                    )
                    continue
                raise pf_res
            pf = pf_res
            limit = await self._entry_price_after_preflight(plan, pf, favored_ask)
            if limit is None:
                continue
            cost = order_cost_micro(order_shares, limit)
            if isinstance(bal_res, BaseException):
                if isinstance(bal_res, Exception):
                    self.db.add_event(
                        "entry_balance_error",
                        {"asset": asset, "error": f"{type(bal_res).__name__}: {bal_res}"},
                        now_ms,
                    )
                    continue
                raise bal_res
            if isinstance(open_res, BaseException):
                if isinstance(open_res, Exception):
                    self.db.add_event(
                        "entry_balance_error",
                        {"asset": asset, "error": f"{type(open_res).__name__}: {open_res}"},
                        now_ms,
                    )
                    continue
                raise open_res
            balance = bal_res
            open_orders = open_res
            reserved = sum(
                order_cost_micro(o.remaining_shares, o.price)
                for o in open_orders
                if o.side.upper() == "BUY" and o.remaining_shares > 0
            )
            spendable = max(0, balance.balance_micro - reserved)
            allowance = balance.allowance_for(pf.exchange_address)
            if allowance is None or allowance < cost:
                self.db.add_event(
                    "entry_blocked_insufficient_allowance",
                    {
                        "asset": asset,
                        "window_id": window.window_id,
                        "required_micro": cost,
                        "allowance_micro": allowance,
                        "spender": pf.exchange_address,
                    },
                    now_ms,
                )
                continue
            if spendable - cost < self.min_liquid_micro:
                self.db.add_event(
                    "entry_blocked_min_liquid",
                    {
                        "asset": asset,
                        "spendable_micro": spendable,
                        "cost_micro": cost,
                        "min_liquid_micro": self.min_liquid_micro,
                    },
                    now_ms,
                )
                continue

            fresh_spot = self.spots.get(asset)
            if fresh_spot is not None and is_adverse_move(side, spot, fresh_spot):
                self.db.add_event(
                    "entry_aborted_stale_spot",
                    {
                        "asset": asset,
                        "window_id": window.window_id,
                        "signal_spot": str(spot),
                        "fresh_spot": str(fresh_spot),
                    },
                    now_ms,
                )
                continue
            fresh_fav_ask = self._book_for(window.window_id, side).best_ask()
            if (
                plan.strategy is Strategy.WINDOW_LOCK
                and fresh_fav_ask is not None
                and fresh_fav_ask > limit
            ):
                self.db.add_event(
                    "entry_aborted_ask_ran_away",
                    {
                        "asset": asset,
                        "window_id": window.window_id,
                        "limit_price": str(limit),
                        "fresh_ask": str(fresh_fav_ask),
                    },
                    now_ms,
                )
                continue
            submit_spot = fresh_spot if fresh_spot is not None else spot
            submit_best_ask = fresh_fav_ask if fresh_fav_ask is not None else favored_ask

            try:
                attempt: OrderAttempt = await self.gateway.place_post_only_buy(
                    token_id=token_id,
                    price=limit,
                    shares=order_shares,
                    best_ask=submit_best_ask,
                    preflight=pf,
                    post_only=(plan.strategy is Strategy.FAIR_VALUE_MAKER),
                )
            except (OrderValidationError, GatewayError) as exc:
                self.db.add_event(
                    "entry_order_validation_failed",
                    {"asset": asset, "window_id": window.window_id, "error": str(exc)},
                    now_ms,
                )
                self._entry_cooldown_until[asset] = now_ms + 1_000
                continue
            except Exception as exc:
                self.db.add_event(
                    "entry_order_submit_error",
                    {
                        "asset": asset,
                        "window_id": window.window_id,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                    now_ms,
                )
                self._entry_cooldown_until[asset] = now_ms + 1_000
                continue

            signal_json = json.dumps(plan.snapshot, default=str, separators=(",", ":"))
            if attempt.status == "accepted" and attempt.order_id:
                order_id = str(attempt.order_id)
                self.db.insert_order(
                    order_id=order_id,
                    client_order_id=attempt.client_order_id,
                    exchange_order_id=order_id,
                    window_id=window.window_id,
                    asset=asset,
                    token_id=token_id,
                    side=side,
                    limit_price=limit,
                    shares=order_shares,
                    status=OrderStatus.OPEN,
                    placed_ts_ms=now_ms,
                    entry_spot_mid=submit_spot,
                    signal_json=signal_json,
                    now_ms=now_ms,
                    strategy=plan.strategy.value,
                    stage=plan.stage.value,
                    allow_non_five=(plan.strategy is Strategy.WINDOW_LOCK),
                )
                self.active_quotes[order_id] = ActiveQuote(
                    db_order_id=order_id,
                    exchange_order_id=order_id,
                    client_order_id=attempt.client_order_id,
                    window_id=window.window_id,
                    asset=asset,
                    token_id=token_id,
                    side=side,
                    limit_price=limit,
                    shares=order_shares,
                    placed_ts_ms=now_ms,
                    entry_spot_mid=submit_spot,
                    strategy=plan.strategy,
                    stage=plan.stage,
                )
                self.db.add_event(
                    "order_placed",
                    {
                        "order_id": order_id,
                        "client_order_id": attempt.client_order_id,
                        "window_id": window.window_id,
                        "asset": asset,
                        "side": side.value,
                        "token_id": token_id,
                        "limit_price": str(limit),
                        "shares": order_shares,
                        "entry_spot_mid": str(submit_spot),
                        "strategy": plan.strategy.value,
                        "stage": plan.stage.value,
                        "edge": plan.snapshot.get(
                            "edge", plan.snapshot.get("net_edge")
                        ),
                        "p_model": plan.snapshot.get("p_model"),
                        "neg_risk": pf.neg_risk,
                        "fee_rate_bps": pf.fee_rate_bps,
                        "reconciled": attempt.reconciled,
                        "post_attempts": attempt.post_attempts,
                    },
                    now_ms,
                )
                slots.add(asset)
                placed += 1
            elif attempt.status == "rejected":
                reject_id = attempt.client_order_id
                self.db.insert_order(
                    order_id=reject_id,
                    client_order_id=attempt.client_order_id,
                    exchange_order_id=None,
                    window_id=window.window_id,
                    asset=asset,
                    token_id=token_id,
                    side=side,
                    limit_price=limit,
                    shares=order_shares,
                    status=OrderStatus.REJECTED,
                    placed_ts_ms=now_ms,
                    entry_spot_mid=spot,
                    signal_json=signal_json,
                    now_ms=now_ms,
                    reject_reason=f"{attempt.code}: {attempt.reason}",
                    strategy=plan.strategy.value,
                    stage=plan.stage.value,
                    allow_non_five=(plan.strategy is Strategy.WINDOW_LOCK),
                )
                self.db.add_event(
                    "order_rejected",
                    {
                        "order_id": reject_id,
                        "window_id": window.window_id,
                        "asset": asset,
                        "code": attempt.code,
                        "reason": attempt.reason,
                    },
                    now_ms,
                )
                self._entry_cooldown_until[asset] = now_ms + 1_000
            else:
                # Ambiguous submission: record, cancel all, latch killswitch as a
                # reconciliation mismatch, and halt entries until manual reset.
                unknown_id = attempt.client_order_id
                self.db.insert_order(
                    order_id=unknown_id,
                    client_order_id=attempt.client_order_id,
                    exchange_order_id=None,
                    window_id=window.window_id,
                    asset=asset,
                    token_id=token_id,
                    side=side,
                    limit_price=limit,
                    shares=order_shares,
                    status=OrderStatus.UNKNOWN,
                    placed_ts_ms=now_ms,
                    entry_spot_mid=spot,
                    signal_json=signal_json,
                    now_ms=now_ms,
                    strategy=plan.strategy.value,
                    stage=plan.stage.value,
                    allow_non_five=(plan.strategy is Strategy.WINDOW_LOCK),
                )
                self.active_quotes[unknown_id] = ActiveQuote(
                    db_order_id=unknown_id,
                    exchange_order_id=None,
                    client_order_id=attempt.client_order_id,
                    window_id=window.window_id,
                    asset=asset,
                    token_id=token_id,
                    side=side,
                    limit_price=limit,
                    shares=order_shares,
                    placed_ts_ms=now_ms,
                    entry_spot_mid=spot,
                    unknown=True,
                    lookup_ids=attempt.candidate_order_ids,
                    strategy=plan.strategy,
                    stage=plan.stage,
                )
                self.db.add_event(
                    "order_submission_unknown",
                    {
                        "order_id": unknown_id,
                        "candidate_order_ids": list(attempt.candidate_order_ids),
                        "reason": attempt.reason,
                        "post_attempts": attempt.post_attempts,
                    },
                    now_ms,
                )
                await self.reconcile_risk(
                    now_ms,
                    mismatch_reasons=[f"ambiguous_order_submission:{unknown_id}"],
                )
                break
        return placed

    # --------------------------------------------------------------- lifecycle
    async def startup(self, now_ms: int | None = None) -> None:
        now = self.clock_ms() if now_ms is None else int(now_ms)
        self._ensure_local_windows_loaded()
        try:
            await self.gateway.list_open_orders()
        except Exception as exc:
            self.db.add_event(
                "startup_list_orders_failed",
                {"error": f"{type(exc).__name__}: {exc}"},
                now,
            )
        # Always run cancel-all on startup: even an empty list_open_orders response
        # or a list failure must not leave a stale exchange order untracked.
        await self.cancel_all_orders("startup_reconcile_cancel_all", now)
        self._startup_done = True
        self.db.add_event("engine_startup", {"ts_ms": now}, now)

    async def _handle_session(self, now_ms: int) -> None:
        state = session_state(now_ms)
        self._last_session = state
        if state.cancel_all_due and self._winddown_key != state.minute_key:
            try:
                await self.cancel_all_orders("pht_wind_down_23:59", now_ms)
            except Exception as exc:
                self.db.add_event(
                    "session_winddown_cancel_error",
                    {"error": f"{type(exc).__name__}: {exc}"},
                    now_ms,
                )
                return
            self._winddown_key = state.minute_key
            self.db.add_event(
                "session_wind_down_cancel_all",
                {"pht_time": state.now_pht.isoformat(), "minute_key": state.minute_key},
                now_ms,
            )
        elif not state.cancel_all_due:
            self._winddown_key = None

    async def tick(self, now_ms: int | None = None) -> int:
        now = self.clock_ms() if now_ms is None else int(now_ms)
        await self._handle_session(now)
        if self.active_quotes and (
            self._last_poll_ms is None or now - self._last_poll_ms >= self.order_poll_interval_ms
        ):
            await self.refresh_orders(now)
        await self.guard_open_quotes(now)
        if self._last_risk_ms is None or now - self._last_risk_ms >= self.risk_interval_ms:
            await self.reconcile_risk(now)
        state = self._last_session or session_state(now)
        if (
            state.entries_allowed
            and self.last_risk_ok
            and not (self.db.get_risk_state() and self.db.get_risk_state().killswitch_latched)
        ):
            await self.place_entries(now)
        if self._last_settlement_ms is None or now - self._last_settlement_ms >= self.settlement_interval_ms:
            await self.process_settlements(now)
        return now

    # ------------------------------------------------------------- reporting
    def open_quote_ids(self) -> list[str]:
        return list(self.active_quotes.keys())


def current_window_id(asset: str, now_ms: int) -> str:
    start, _ = window_bounds(int(now_ms) // 1000)
    return window_id_for(asset, start)
