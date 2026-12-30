"""One-shot real-money smoke test: post one post-only 5-share bid in $0.40-$0.50.

No autonomous strategy loop is started. The command:
1. discovers the current 15m window for the requested asset;
2. picks a side whose best ask is strictly above a tick-floored bid in $0.40-$0.50;
3. runs the strict preflight/sign/post-only pipeline (gateway enforces tick, no-cross, 5 shares);
4. monitors the order with heartbeat active, cancels any unfilled remainder at 25s TTL;
5. if filled (partially or fully), waits for Gamma resolution, records settlement,
   and redeems winning shares on-chain when payout is positive;
6. exits cleanly after canceling any remainder and stopping the heartbeat.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from turbo_edge_live.approvals import Web3Chain, configure_chain_funder
from turbo_edge_live.config import Settings
from turbo_edge_live.db import Database
from turbo_edge_live.discovery import (
    AsyncGammaClient,
    DiscoveryError,
    MalformedOutcomePrices,
    window_bounds,
)
from turbo_edge_live.domain import ALLOWED_ASSETS, OrderStatus, Side, Window
from turbo_edge_live.gateway import (
    BookSnapshot,
    ClobGateway,
    GatewayError,
    OrderAttempt,
    Preflight,
    PreflightError,
    create_gateway,
)
from turbo_edge_live.heartbeat import HeartbeatService
from turbo_edge_live.money import (
    as_decimal,
    floor_to_tick,
    format_usdc,
    order_cost_micro,
    shares_to_micro,
)
from turbo_edge_live.redeem import FunderRedeemer

log = logging.getLogger(__name__)

SMOKE_SHARES = 5
SMOKE_MIN_PRICE = Decimal("0.40")
SMOKE_TARGET_PRICE = Decimal("0.45")
SMOKE_MAX_PRICE = Decimal("0.50")
SMOKE_QUOTE_TTL_MS = 25_000


@dataclass(frozen=True, slots=True)
class SmokeResult:
    success: bool
    asset: str
    shares: int
    window_id: str | None
    side: Side | None
    token_id: str | None
    bid_price: Decimal | None
    cost_micro: int
    order_id: str | None
    status: str
    filled_shares: Decimal
    canceled_remaining: bool
    winning_side: Side | None
    settlement_payout_micro: int | None
    redeemed_tx_hash: str | None
    message: str


def smoke_bid_price(best_ask: Decimal | None, tick_size: Decimal) -> Decimal | None:
    """Choose the tick-floored maker bid in [$0.40, $0.50] strictly below ask."""
    if best_ask is None or best_ask <= 0 or tick_size <= 0:
        return None
    target = floor_to_tick(SMOKE_TARGET_PRICE, tick_size)
    if target < SMOKE_MIN_PRICE or target > SMOKE_MAX_PRICE:
        return None
    if target >= best_ask:
        return None
    return target


def _book_best_ask(snapshot: BookSnapshot) -> Decimal | None:
    if not snapshot.asks:
        return None
    positive = [price for price, size in snapshot.asks if size > 0]
    return min(positive) if positive else None


def _apply_smoke_fill(
    db: Database,
    *,
    order_id: str,
    window: Window,
    token_id: str,
    side: Side,
    price: Decimal,
    previous_cumulative: Decimal,
    cumulative: Decimal,
    now_ms: int,
) -> tuple[Decimal, int]:
    shares = Decimal(SMOKE_SHARES)
    if cumulative > shares:
        cumulative = shares
    if cumulative <= previous_cumulative:
        return previous_cumulative, 0
    delta = cumulative - previous_cumulative
    notional = order_cost_micro(delta, price)
    db.insert_fill(
        order_id=order_id,
        window_id=window.window_id,
        asset=window.asset,
        side=side,
        token_id=token_id,
        price=price,
        shares=delta,
        notional_micro=notional,
        filled_ts_ms=now_ms,
    )
    db.add_position_fill(
        window_id=window.window_id,
        asset=window.asset,
        token_id=token_id,
        side=side,
        shares=delta,
        cost_micro=notional,
        ts_ms=now_ms,
    )
    db.add_event(
        "smoke_fill",
        {
            "order_id": order_id,
            "window_id": window.window_id,
            "side": side.value,
            "price": str(price),
            "shares": str(delta),
            "notional_micro": notional,
        },
        now_ms,
    )
    return cumulative, notional


async def _resolve_unknown_order(
    gateway: Any, attempt: OrderAttempt
) -> tuple[str | None, Any | None]:
    for candidate in attempt.candidate_order_ids:
        try:
            state = await gateway.get_order(candidate)
        except Exception:
            continue
        if state is not None:
            return state.order_id, state
    return None, None


_SMOKE_MARKOUT_HORIZONS_S = (10, 30)
SMOKE_MARKOUT_ATTEMPT_LIMIT = 2
SMOKE_MARKOUT_MAX_WAIT_MS = 35_000


async def _smoke_midpoint(gateway: Any, token_id: str) -> Decimal | None:
    """Resolve Polymarket mid via midpoint endpoint, else the two-sided book."""
    midpoint_getter = getattr(gateway, "get_midpoint", None)
    if callable(midpoint_getter):
        try:
            value = await midpoint_getter(token_id)
            if isinstance(value, Decimal):
                return value
            return as_decimal(value)
        except Exception:
            pass
    book_getter = getattr(gateway, "get_order_book", None)
    if callable(book_getter):
        try:
            snapshot = await book_getter(token_id)
            bids = [
                (price, size)
                for price, size in getattr(snapshot, "bids", ())
                if size > 0
            ]
            asks = [
                (price, size)
                for price, size in getattr(snapshot, "asks", ())
                if size > 0
            ]
            if bids and asks:
                best_bid = max(price for price, _size in bids)
                best_ask = min(price for price, _size in asks)
                return (best_bid + best_ask) / Decimal("2")
        except Exception:
            pass
    return None


async def _record_smoke_markouts(
    db: Database,
    gateway: Any,
    *,
    order_id: str,
    token_id: str,
    clock: Callable[[], int],
    sleep: Callable[[float], Any],
    attempts: dict[tuple[int, int], int],
    wait_until_ms: int | None = None,
) -> int:
    """Record Polymarket mid at +10s/+30s after smoke fills (spec observability).

    ``wait_until_ms`` is used on final return paths so partial/full smoke fills
    still get both horizons even when the run would otherwise exit early.
    """
    rows = [row for row in db.list_fills(limit=500) if row.order_id == order_id]
    pending: list[tuple[Any, int, tuple[int, int]]] = []
    for row in rows:
        for horizon_s in _SMOKE_MARKOUT_HORIZONS_S:
            existing = getattr(row, f"markout_{horizon_s}s_mid", None)
            if existing is not None:
                continue
            key = (int(row.id), horizon_s)
            if attempts.get(key, 0) >= SMOKE_MARKOUT_ATTEMPT_LIMIT:
                continue
            pending.append((row, horizon_s, key))
    recorded = 0
    for row, horizon_s, key in pending:
        due_ts = int(row.filled_ts_ms) + horizon_s * 1000
        now = clock()
        if wait_until_ms is not None:
            target = min(due_ts, int(wait_until_ms))
            if now < target:
                await sleep((target - now) / 1000.0)
                now = clock()
        if now < due_ts:
            continue
        if wait_until_ms is not None and now > int(wait_until_ms):
            continue
        attempts[key] = attempts.get(key, 0) + 1
        mid = await _smoke_midpoint(gateway, token_id)
        if mid is None or mid <= 0:
            db.add_event(
                "smoke_markout_unavailable",
                {"fill_id": int(row.id), "horizon_s": horizon_s},
                clock(),
            )
            continue
        db.record_markout(int(row.id), horizon_s, mid, clock())
        db.add_event(
            f"smoke_markout_{horizon_s}s",
            {
                "fill_id": int(row.id),
                "order_id": order_id,
                "token_id": token_id,
                "mid": str(mid),
            },
            clock(),
        )
        recorded += 1
    return recorded


async def run_smoke_test(
    settings: Settings,
    *,
    asset: str = "DOGE",
    shares: int = SMOKE_SHARES,
    gateway: ClobGateway | Any | None = None,
    gamma: AsyncGammaClient | Any | None = None,
    db: Database | None = None,
    chain: Web3Chain | Any | None = None,
    heartbeat: HeartbeatService | Any | None = None,
    clock_ms: Callable[[], int] | None = None,
    sleep: Callable[[float], Any] = asyncio.sleep,
    fill_timeout_s: float = 25.0,
    resolution_timeout_s: float = 180.0,
    poll_interval_s: float = 1.0,
    discover_attempts: int = 3,
) -> SmokeResult:
    if asset not in ALLOWED_ASSETS:
        raise ValueError(f"smoke-test asset must be one of {', '.join(ALLOWED_ASSETS)}")
    if int(shares) != SMOKE_SHARES:
        raise ValueError("smoke-test enforces exactly 5 shares")

    clock = clock_ms or (lambda: int(time.time() * 1000))
    own_db = db is None
    own_gateway = gateway is None
    own_gamma = gamma is None
    db_obj: Database | None = db
    gateway_obj: Any = gateway
    gamma_obj: Any = gamma
    chain_obj: Any = chain
    heartbeat_obj: Any = heartbeat
    heartbeat_started = False
    order_id: str | None = None
    order_terminal = False
    unresolved_cancel_pending = False
    markout_attempts: dict[tuple[int, int], int] = {}

    def fail(
        message: str,
        *,
        window: Window | None = None,
        side: Side | None = None,
        token_id: str | None = None,
        bid_price: Decimal | None = None,
        cost_micro: int = 0,
        status: str = "failed",
        filled_shares: Decimal = Decimal("0"),
        canceled_remaining: bool = False,
        winning_side: Side | None = None,
        payout: int | None = None,
        redeemed_tx: str | None = None,
    ) -> SmokeResult:
        return SmokeResult(
            success=False,
            asset=asset,
            shares=SMOKE_SHARES,
            window_id=window.window_id if window is not None else None,
            side=side,
            token_id=token_id,
            bid_price=bid_price,
            cost_micro=cost_micro,
            order_id=order_id,
            status=status,
            filled_shares=filled_shares,
            canceled_remaining=canceled_remaining,
            winning_side=winning_side,
            settlement_payout_micro=payout,
            redeemed_tx_hash=redeemed_tx,
            message=message,
        )

    try:
        if db_obj is None:
            db_obj = Database(settings.db_path)
        if gateway_obj is None:
            gateway_obj = await create_gateway(settings)
        if gamma_obj is None:
            gamma_obj = AsyncGammaClient(base_url=settings.gamma_url)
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
        if heartbeat_obj is None:
            heartbeat_obj = HeartbeatService(gateway_obj)

        await heartbeat_obj.start(require_initial=True)
        heartbeat_started = True

        # Clear stale resting orders before the single smoke quote.
        await gateway_obj.cancel_all()

        now = clock()
        t_start, _t_end = window_bounds(now // 1000)
        window: Window | None = None
        last_discover_error: str | None = None
        for attempt in range(max(1, int(discover_attempts))):
            try:
                window = await gamma_obj.discover(asset, t_start, now)
                break
            except DiscoveryError as exc:
                last_discover_error = str(exc)
                if attempt + 1 < discover_attempts:
                    await sleep(poll_interval_s)
                    now = clock()
        if window is None:
            return fail(
                f"window discovery failed for {asset}: {last_discover_error or 'unknown'}"
            )
        window = db_obj.upsert_window(window, now)
        db_obj.add_event(
            "smoke_window_discovered",
            {
                "window_id": window.window_id,
                "asset": asset,
                "t_start": window.t_start,
                "t_end": window.t_end,
            },
            now,
        )

        try:
            up_book = await gateway_obj.get_order_book(window.up_token_id)
            down_book = await gateway_obj.get_order_book(window.down_token_id)
        except Exception as exc:
            return fail(
                f"order book fetch failed: {type(exc).__name__}: {exc}",
                window=window,
            )

        candidates: list[tuple[Side, str, BookSnapshot, Decimal]] = []
        for side, token_id, book in (
            (Side.UP, window.up_token_id, up_book),
            (Side.DOWN, window.down_token_id, down_book),
        ):
            ask = _book_best_ask(book)
            if ask is not None:
                candidates.append((side, token_id, book, ask))
        candidates.sort(key=lambda item: item[3], reverse=True)

        chosen_side: Side | None = None
        chosen_token: str | None = None
        chosen_ask: Decimal | None = None
        chosen_pf: Preflight | None = None
        chosen_bid: Decimal | None = None
        last_preflight_error: str | None = None
        for side, token_id, _book, ask in candidates:
            try:
                pf = await gateway_obj.preflight(token_id)
            except (PreflightError, GatewayError) as exc:
                last_preflight_error = str(exc)
                continue
            bid = smoke_bid_price(ask, pf.tick_size)
            if bid is not None:
                chosen_side = side
                chosen_token = token_id
                chosen_ask = ask
                chosen_pf = pf
                chosen_bid = bid
                break
        if (
            chosen_side is None
            or chosen_token is None
            or chosen_ask is None
            or chosen_pf is None
            or chosen_bid is None
        ):
            detail = f"; preflight: {last_preflight_error}" if last_preflight_error else ""
            return fail(
                "no safe post-only bid in $0.40-$0.50 below best ask" + detail,
                window=window,
            )

        cost_micro = order_cost_micro(SMOKE_SHARES, chosen_bid)
        try:
            attempt = await gateway_obj.place_post_only_buy(
                token_id=chosen_token,
                price=chosen_bid,
                shares=SMOKE_SHARES,
                best_ask=chosen_ask,
                preflight=chosen_pf,
            )
        except Exception as exc:
            return fail(
                f"order submission failed before post: {type(exc).__name__}: {exc}",
                window=window,
                side=chosen_side,
                token_id=chosen_token,
                bid_price=chosen_bid,
                cost_micro=cost_micro,
            )

        if attempt.status == "rejected":
            db_obj.add_event(
                "smoke_order_rejected",
                {
                    "window_id": window.window_id,
                    "code": attempt.code,
                    "reason": attempt.reason,
                },
                clock(),
            )
            return fail(
                f"order rejected: {attempt.code}: {attempt.reason}",
                window=window,
                side=chosen_side,
                token_id=chosen_token,
                bid_price=chosen_bid,
                cost_micro=cost_micro,
                status="rejected",
            )

        order_id = attempt.order_id
        initial_state: Any | None = None
        if attempt.status == "unknown" or order_id is None:
            # Cancel everything first, then resolve candidate order IDs.
            cancel_all_ok = False
            try:
                await gateway_obj.cancel_all()
                cancel_all_ok = True
            except Exception as exc:
                db_obj.add_event(
                    "smoke_cancel_all_failed",
                    {"error": f"{type(exc).__name__}: {exc}"},
                    clock(),
                )
            order_id, initial_state = await _resolve_unknown_order(gateway_obj, attempt)
            if order_id is None:
                unresolved_cancel_pending = not cancel_all_ok
                db_obj.add_event(
                    "smoke_order_unknown",
                    {
                        "window_id": window.window_id,
                        "reason": attempt.reason,
                        "candidates": list(attempt.candidate_order_ids),
                    },
                    clock(),
                )
                return fail(
                    f"order submission unresolved: {attempt.reason or 'unknown'}",
                    window=window,
                    side=chosen_side,
                    token_id=chosen_token,
                    bid_price=chosen_bid,
                    cost_micro=cost_micro,
                    status="unknown",
                )

        placed_at = clock()
        db_obj.insert_order(
            order_id=order_id,
            client_order_id=attempt.client_order_id,
            exchange_order_id=order_id,
            window_id=window.window_id,
            asset=asset,
            token_id=chosen_token,
            side=chosen_side,
            limit_price=chosen_bid,
            shares=SMOKE_SHARES,
            status=OrderStatus.OPEN,
            placed_ts_ms=placed_at,
            entry_spot_mid=None,
            signal_json='{"strategy":"smoke_test","stage":"smoke_test"}',
            now_ms=placed_at,
        )

        cumulative = Decimal("0")
        filled_cost = 0
        canceled_remaining = False
        final_order_status = OrderStatus.OPEN
        deadline = placed_at + int(fill_timeout_s * 1000)
        state = initial_state

        async def read_state() -> Any | None:
            nonlocal state
            try:
                latest = await gateway_obj.get_order(order_id)
            except Exception:
                return state
            if latest is not None:
                state = latest
            return state

        await read_state()
        while True:
            now = clock()
            if state is not None:
                try:
                    new_cum = Decimal(str(getattr(state, "size_matched", Decimal("0"))))
                except Exception:
                    new_cum = cumulative
                cumulative, added = _apply_smoke_fill(
                    db_obj,
                    order_id=order_id,
                    window=window,
                    token_id=chosen_token,
                    side=chosen_side,
                    price=chosen_bid,
                    previous_cumulative=cumulative,
                    cumulative=new_cum,
                    now_ms=now,
                )
                if added:
                    filled_cost += added
                    db_obj.update_order_fill(order_id, cumulative, filled_cost, now)
                    await _record_smoke_markouts(
                        db_obj,
                        gateway_obj,
                        order_id=order_id,
                        token_id=chosen_token,
                        clock=clock,
                        sleep=sleep,
                        attempts=markout_attempts,
                        wait_until_ms=None,
                    )
                status_upper = str(getattr(state, "status", "")).upper()
                if status_upper in {
                    "MATCHED",
                    "FILLED",
                    "FILLED_FULLY",
                } and cumulative >= Decimal(SMOKE_SHARES):
                    final_order_status = OrderStatus.FILLED
                    order_terminal = True
                    db_obj.set_order_status(order_id, final_order_status, now)
                    break
                if status_upper in {
                    "CANCELED",
                    "CANCELLED",
                    "INVALID",
                    "EXPIRED",
                }:
                    final_order_status = OrderStatus.CANCELED
                    order_terminal = True
                    db_obj.set_order_status(
                        order_id, final_order_status, now, cancel_reason=f"exchange_{status_upper.lower()}"
                    )
                    break
                if cumulative >= Decimal(SMOKE_SHARES):
                    final_order_status = OrderStatus.FILLED
                    order_terminal = True
                    db_obj.set_order_status(order_id, final_order_status, now)
                    break
            if now >= deadline:
                cancel_confirmed = False
                try:
                    cancel_result = await gateway_obj.cancel_orders([order_id])
                    canceled_ids = set(getattr(cancel_result, "canceled", ()) or ())
                    not_canceled = getattr(cancel_result, "not_canceled", {}) or {}
                    if order_id in not_canceled or order_id not in canceled_ids:
                        detail = not_canceled.get(order_id, "cancel not confirmed")
                        raise GatewayError(f"cancel not confirmed for {order_id}: {detail}")
                    canceled_remaining = True
                    cancel_confirmed = True
                    db_obj.add_event(
                        "smoke_ttl_cancel",
                        {"order_id": order_id, "window_id": window.window_id},
                        now,
                    )
                except Exception as exc:
                    db_obj.add_event(
                        "smoke_cancel_failed",
                        {"order_id": order_id, "error": f"{type(exc).__name__}: {exc}"},
                        now,
                    )
                    # Fall back to cancel-all before declaring failure.
                    try:
                        await gateway_obj.cancel_all()
                        canceled_remaining = True
                        cancel_confirmed = True
                        db_obj.add_event(
                            "smoke_ttl_cancel_all_fallback",
                            {"order_id": order_id, "window_id": window.window_id},
                            now,
                        )
                    except Exception as exc2:
                        db_obj.add_event(
                            "smoke_cancel_all_failed",
                            {"order_id": order_id, "error": f"{type(exc2).__name__}: {exc2}"},
                            now,
                        )
                # Re-read final state after cancel to capture racing fills.
                await read_state()
                if state is not None:
                    try:
                        new_cum = Decimal(str(getattr(state, "size_matched", Decimal("0"))))
                    except Exception:
                        new_cum = cumulative
                    cumulative, added = _apply_smoke_fill(
                        db_obj,
                        order_id=order_id,
                        window=window,
                        token_id=chosen_token,
                        side=chosen_side,
                        price=chosen_bid,
                        previous_cumulative=cumulative,
                        cumulative=new_cum,
                        now_ms=clock(),
                    )
                    if added:
                        filled_cost += added
                        db_obj.update_order_fill(order_id, cumulative, filled_cost, clock())
                if not cancel_confirmed:
                    # Leave order_terminal=False so the finally block retries with
                    # heartbeat still active, and report the failed cancel honestly.
                    return fail(
                        "smoke bid cancel failed; order may still be live",
                        window=window,
                        side=chosen_side,
                        token_id=chosen_token,
                        bid_price=chosen_bid,
                        cost_micro=cost_micro,
                        status="cancel_failed",
                        filled_shares=cumulative,
                        canceled_remaining=False,
                    )
                final_order_status = (
                    OrderStatus.FILLED
                    if cumulative >= Decimal(SMOKE_SHARES)
                    else OrderStatus.CANCELED
                )
                order_terminal = True
                db_obj.set_order_status(
                    order_id,
                    final_order_status,
                    clock(),
                    cancel_reason=(
                        None if final_order_status is OrderStatus.FILLED else "smoke_ttl_25s"
                    ),
                )
                break
            await sleep(poll_interval_s)
            await read_state()

        now = clock()
        if cumulative <= 0:
            return SmokeResult(
                success=True,
                asset=asset,
                shares=SMOKE_SHARES,
                window_id=window.window_id,
                side=chosen_side,
                token_id=chosen_token,
                bid_price=chosen_bid,
                cost_micro=cost_micro,
                order_id=order_id,
                status="canceled_unfilled",
                filled_shares=Decimal("0"),
                canceled_remaining=canceled_remaining,
                winning_side=None,
                settlement_payout_micro=None,
                redeemed_tx_hash=None,
                message=(
                    f"unfilled bid {chosen_bid} canceled after {fill_timeout_s:.0f}s; "
                    "smoke order lifecycle verified"
                ),
            )

        # Wait for window end + Gamma resolution for the filled shares.
        deadline = max(now, window.t_end_ms) + int(resolution_timeout_s * 1000)
        winning_side: Side | None = None
        while True:
            now = clock()
            await _record_smoke_markouts(
                db_obj,
                gateway_obj,
                order_id=order_id,
                token_id=chosen_token,
                clock=clock,
                sleep=sleep,
                attempts=markout_attempts,
                wait_until_ms=None,
            )
            if now >= window.t_end_ms:
                try:
                    winning_side = await gamma_obj.fetch_outcome(asset, window.t_start)
                except (MalformedOutcomePrices, DiscoveryError) as exc:
                    db_obj.add_event(
                        "smoke_resolution_error",
                        {"window_id": window.window_id, "error": str(exc)},
                        now,
                    )
                    winning_side = None
                if winning_side is not None:
                    break
            if now >= deadline:
                await _record_smoke_markouts(
                    db_obj,
                    gateway_obj,
                    order_id=order_id,
                    token_id=chosen_token,
                    clock=clock,
                    sleep=sleep,
                    attempts=markout_attempts,
                    wait_until_ms=clock() + SMOKE_MARKOUT_MAX_WAIT_MS,
                )
                return fail(
                    "filled order but window resolution timed out",
                    window=window,
                    side=chosen_side,
                    token_id=chosen_token,
                    bid_price=chosen_bid,
                    cost_micro=cost_micro,
                    status="resolution_timeout",
                    filled_shares=cumulative,
                    canceled_remaining=canceled_remaining,
                )
            wait_ms = min(int(poll_interval_s * 1000), max(1, deadline - now))
            if now < window.t_end_ms:
                wait_ms = min(wait_ms, max(1, window.t_end_ms - now))
            await sleep(wait_ms / 1000.0)

        now = clock()
        positions = db_obj.active_positions_for_window(window.window_id)
        payout_by_position: dict[int, int] = {}
        total_payout = 0
        for position in positions:
            payout = (
                shares_to_micro(position.shares)
                if chosen_side is winning_side
                else 0
            )
            payout_by_position[position.id] = payout
            total_payout += payout
        db_obj.close_positions_for_window(window.window_id, payout_by_position, now)
        db_obj.resolve_window(window.window_id, winning_side, now)
        settlement = db_obj.insert_settlement(
            window_id=window.window_id,
            asset=asset,
            winning_side=winning_side,
            payout_micro=total_payout,
            cost_micro=filled_cost,
            settled_ts_ms=now,
            condition_id=window.condition_id,
        )
        db_obj.add_event(
            "smoke_settled",
            {
                "window_id": window.window_id,
                "winning_side": winning_side.value,
                "payout_micro": total_payout,
                "cost_micro": filled_cost,
                "filled_shares": str(cumulative),
            },
            now,
        )

        redeemed_tx: str | None = None
        redeem_error: str | None = None
        if total_payout > 0:
            if not window.condition_id or chain_obj is None:
                redeem_error = "missing condition_id or chain adapter"
            else:
                try:
                    redeemed_tx = await asyncio.to_thread(
                        redemption_target.redeem_positions, window.condition_id
                    )
                    db_obj.mark_redeemed(settlement.id, redeemed_tx, clock())
                    db_obj.add_event(
                        "smoke_redeemed",
                        {
                            "window_id": window.window_id,
                            "payout_micro": total_payout,
                            "tx_hash": redeemed_tx,
                        },
                        clock(),
                    )
                except Exception as exc:
                    redeem_error = f"{type(exc).__name__}: {exc}"
                    db_obj.mark_redeem_failed(settlement.id, redeem_error)
                    db_obj.add_event(
                        "smoke_redeem_failed",
                        {"window_id": window.window_id, "error": redeem_error},
                        clock(),
                    )

        if redeem_error is not None:
            await _record_smoke_markouts(
                db_obj,
                gateway_obj,
                order_id=order_id,
                token_id=chosen_token,
                clock=clock,
                sleep=sleep,
                attempts=markout_attempts,
                wait_until_ms=clock() + SMOKE_MARKOUT_MAX_WAIT_MS,
            )
            return fail(
                f"settled but redemption failed: {redeem_error}",
                window=window,
                side=chosen_side,
                token_id=chosen_token,
                bid_price=chosen_bid,
                cost_micro=cost_micro,
                status="redeem_failed",
                filled_shares=cumulative,
                canceled_remaining=canceled_remaining,
                winning_side=winning_side,
                payout=total_payout,
            )

        await _record_smoke_markouts(
            db_obj,
            gateway_obj,
            order_id=order_id,
            token_id=chosen_token,
            clock=clock,
            sleep=sleep,
            attempts=markout_attempts,
            wait_until_ms=clock() + SMOKE_MARKOUT_MAX_WAIT_MS,
        )
        return SmokeResult(
            success=True,
            asset=asset,
            shares=SMOKE_SHARES,
            window_id=window.window_id,
            side=chosen_side,
            token_id=chosen_token,
            bid_price=chosen_bid,
            cost_micro=cost_micro,
            order_id=order_id,
            status="settled",
            filled_shares=cumulative,
            canceled_remaining=canceled_remaining,
            winning_side=winning_side,
            settlement_payout_micro=total_payout,
            redeemed_tx_hash=redeemed_tx,
            message=(
                f"smoke order settled: side={chosen_side.value} winner={winning_side.value} "
                f"filled={cumulative} payout={format_usdc(total_payout)}"
            ),
        )
    finally:
        # Safety: if we leave with a live/unresolved order, cancel while heartbeat is active.
        if gateway_obj is not None and ((not order_terminal and order_id) or unresolved_cancel_pending):
            canceled = False
            if order_id:
                try:
                    result = await gateway_obj.cancel_orders([order_id])
                    not_canceled = getattr(result, "not_canceled", {}) or {}
                    canceled_ids = getattr(result, "canceled", ()) or ()
                    canceled = order_id in canceled_ids and order_id not in not_canceled
                except Exception:
                    canceled = False
            if not canceled:
                with contextlib.suppress(Exception):
                    await gateway_obj.cancel_all()
        if heartbeat_started and heartbeat_obj is not None:
            with contextlib.suppress(Exception):
                await heartbeat_obj.stop()
        if own_gateway and gateway_obj is not None and hasattr(gateway_obj, "aclose"):
            with contextlib.suppress(Exception):
                await gateway_obj.aclose()
        if own_gamma and gamma_obj is not None and hasattr(gamma_obj, "aclose"):
            with contextlib.suppress(Exception):
                await gamma_obj.aclose()
        if own_db and db_obj is not None:
            db_obj.close()


__all__ = [
    "SMOKE_MAX_PRICE",
    "SMOKE_MIN_PRICE",
    "SMOKE_SHARES",
    "SMOKE_TARGET_PRICE",
    "SmokeResult",
    "run_smoke_test",
    "smoke_bid_price",
]
