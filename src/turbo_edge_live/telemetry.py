"""Atomic live telemetry sidecar for the read-only dashboard.

Writes a compact JSON snapshot next to the SQLite DB (``<db>.telemetry.json``)
so the dashboard displays real-time feed ages, heartbeat health, and per-asset
strategy gate diagnostics without bloating SQLite or touching secrets.
"""

from __future__ import annotations

import json
import math
import os
from decimal import Decimal
from pathlib import Path
from typing import Any

from turbo_edge_live.adverse import (
    ADVERSE_MOVE_THRESHOLD,
    MAX_QUOTE_TTL_MS,
    adverse_move_fraction,
    is_adverse_move,
)
from turbo_edge_live.discovery import align_window_start
from turbo_edge_live.domain import ALLOWED_ASSETS, Side
from turbo_edge_live.money import CENT, floor_to_tick
from turbo_edge_live.orderbook import favored_side
from turbo_edge_live.session import session_state
from turbo_edge_live.strategy import (
    FAIR_VALUE_ASK_RANGE,
    FAIR_VALUE_MIN_EDGE,
    FAIR_VALUE_MIN_SPREAD,
    FLAT_STRIKE_MIN_MOVE,
    STAGE_EARLY_MS,
    WINDOW_SECONDS,
)
from turbo_edge_live.volatility import MIN_SIGMA_1M, normal_cdf, sigma_remaining

SPOT_STALE_MS = 5_000


def _asset_telemetry(
    asset: str,
    *,
    engine: Any,
    db: Any,
    now_ms: int,
    kill_latched: bool,
    entries_allowed: bool,
    session_reason: str | None,
    active_pos_assets: set[str],
    slots_used: int,
) -> dict[str, Any]:
    t_start = align_window_start(now_ms // 1000)
    window_id = f"{asset.lower()}-updown-15m-{t_start}"
    windows = getattr(engine, "windows", {}) or {}
    window = windows.get(window_id)
    if window is None and hasattr(db, "get_window"):
        window = db.get_window(window_id)

    spots = getattr(engine, "spots", {}) or {}
    spot_ts_map = getattr(engine, "spot_ts_ms", {}) or {}
    spot: Decimal | None = spots.get(asset)
    spot_ts: int | None = spot_ts_map.get(asset)
    spot_age_ms = (now_ms - int(spot_ts)) if spot_ts is not None else None

    s0: Decimal | None = getattr(window, "open_strike", None) if window is not None else None
    move_bps: float | None = None
    flat_blocked: bool | None = None
    if spot is not None and s0 is not None and spot > 0 and s0 > 0:
        move = abs(spot - s0) / s0
        move_bps = float(move * Decimal("10000"))
        flat_blocked = move < FLAT_STRIKE_MIN_MOVE

    sigma_fn = getattr(engine, "sigma_1m", None)
    sigma_1m = sigma_fn(asset) if callable(sigma_fn) else None
    sigma_1m_bps = (float(sigma_1m) * 10_000.0) if isinstance(sigma_1m, (int, float)) else None

    books = getattr(engine, "books", {}) or {}
    book_ts_map = getattr(engine, "book_ts_ms", {}) or {}
    up_book = books.get((window_id, Side.UP))
    down_book = books.get((window_id, Side.DOWN))
    book_ages = [
        now_ms - int(ts)
        for key in ((window_id, Side.UP), (window_id, Side.DOWN))
        if (ts := book_ts_map.get(key)) is not None
    ]
    book_age_ms = min(book_ages) if book_ages else None

    fav_side: Side | None = None
    fav_ask: Decimal | None = None
    best_bid: Decimal | None = None
    opp_ask: Decimal | None = None
    spread: Decimal | None = None
    limit_price: Decimal | None = None
    tick = CENT

    if up_book is not None and down_book is not None:
        fav = favored_side(up_book, down_book)
        if fav is not None:
            fav_side, fav_ask = fav
            fav_book = up_book if fav_side is Side.UP else down_book
            opp_book = down_book if fav_side is Side.UP else up_book
            best_bid = fav_book.best_bid()
            opp_ask = opp_book.best_ask()
            if best_bid is not None and fav_ask is not None:
                spread = fav_ask - best_bid
                raw_limit = floor_to_tick(fav_ask, tick)
                if raw_limit > 0:
                    limit_price = raw_limit

    active_quotes = getattr(engine, "active_quotes", {}) or {}
    active_quote = next(
        (q for q in active_quotes.values() if getattr(q, "asset", None) == asset),
        None,
    )

    elapsed_ms = (now_ms - window.t_start_ms) if window is not None else (now_ms - t_start * 1000)
    tau_sec = max(0.0, WINDOW_SECONDS - (elapsed_ms / 1000.0))

    calc_side = getattr(active_quote, "side", None) or fav_side
    p_model: float | None = None
    z_score: float | None = None
    if (
        calc_side is not None
        and spot is not None
        and s0 is not None
        and spot > 0
        and s0 > 0
        and isinstance(sigma_1m, (int, float))
        and sigma_1m > 0
        and tau_sec > 0
    ):
        sig_rem = sigma_remaining(float(sigma_1m), tau_sec)
        ratio = float(spot / s0)
        if sig_rem is not None and sig_rem > 0 and ratio > 0:
            x = math.log(ratio)
            z_score = calc_side.direction * x / sig_rem
            p_model = normal_cdf(z_score)

    effective_limit = getattr(active_quote, "limit_price", None) or limit_price
    net_edge_cents: float | None = None
    if p_model is not None and effective_limit is not None:
        net_edge_cents = (p_model - float(effective_limit)) * 100.0

    adverse_bps: float | None = None
    adverse_tripped: bool | None = None
    ttl_remaining_ms: int | None = None
    order_status = "NO_ORDER"
    if active_quote is not None:
        order_status = "UNKNOWN" if getattr(active_quote, "unknown", False) else "OPEN"
        placed_ts = int(getattr(active_quote, "placed_ts_ms", 0) or 0)
        if placed_ts > 0:
            ttl_remaining_ms = max(0, MAX_QUOTE_TTL_MS - max(0, now_ms - placed_ts))
        entry_spot = getattr(active_quote, "entry_spot_mid", None)
        if entry_spot is not None and spot is not None and entry_spot > 0 and spot > 0:
            frac = adverse_move_fraction(active_quote.side, entry_spot, spot)
            adverse_bps = float(frac * Decimal("10000"))
            adverse_tripped = is_adverse_move(active_quote.side, entry_spot, spot)

    # Exact gate diagnosis matching strategy.py / engine.py
    gate_status = "SIGNAL_LIVE"
    gate_detail = "All gates clear — ready to quote"
    if kill_latched:
        gate_status, gate_detail = "KILL_SWITCH", "Kill switch latched"
    elif not entries_allowed:
        gate_status, gate_detail = "SESSION_PAUSED", session_reason or "Outside PHT session"
    elif active_quote is not None:
        gate_status, gate_detail = "QUOTING", f"Resting {active_quote.side.value} @ {active_quote.limit_price}"
    elif asset in active_pos_assets:
        gate_status, gate_detail = "IN_POSITION", "Holding active position this window"
    elif slots_used >= 3:
        gate_status, gate_detail = "SLOTS_FULL", "Global 3-slot exposure cap active"
    elif window is None:
        gate_status, gate_detail = "NO_WINDOW", "Waiting for Gamma window discovery"
    elif elapsed_ms < STAGE_EARLY_MS[0]:
        wait_s = max(0.0, (STAGE_EARLY_MS[0] - elapsed_ms) / 1000.0)
        gate_status, gate_detail = "PRE_WINDOW", f"Stage early opens in {wait_s:.0f}s"
    elif elapsed_ms > STAGE_EARLY_MS[1]:
        gate_status = "STAGE_CLOSED"
        gate_detail = f"Past {STAGE_EARLY_MS[1] // 1000}s stage_early cutoff"
    elif spot is None or spot <= 0 or (spot_age_ms is not None and spot_age_ms > SPOT_STALE_MS):
        gate_status, gate_detail = "NO_SPOT", "Binance spot missing or stale (>5s)"
    elif s0 is None or s0 <= 0:
        gate_status, gate_detail = "NO_S0", "Waiting for window S0 strike"
    elif flat_blocked:
        gate_status, gate_detail = "FLAT_STRIKE", f"Move {move_bps:.1f} bps < 12.0 bps"
    elif sigma_1m is None:
        gate_status, gate_detail = "NO_VOL", "Need 31 closed 1m candles"
    elif fav_side is None or fav_ask is None:
        gate_status, gate_detail = "NO_BOOK", "Waiting for two-sided Polymarket book"
    elif not (FAIR_VALUE_ASK_RANGE[0] <= fav_ask <= FAIR_VALUE_ASK_RANGE[1]):
        gate_status, gate_detail = "ASK_OUT_OF_RANGE", f"Fav ask {fav_ask} outside [0.52, 0.75]"
    elif best_bid is None or spread is None or spread < FAIR_VALUE_MIN_SPREAD:
        gate_status = "SPREAD_TIGHT"
        gate_detail = f"Spread {spread or '—'} < {FAIR_VALUE_MIN_SPREAD}"
    elif limit_price is None or limit_price >= fav_ask:
        gate_status, gate_detail = "BID_CROSSED", "Bid + tick would cross best ask"
    elif opp_ask is not None and limit_price > Decimal("1") - opp_ask - tick:
        gate_status, gate_detail = "CROSS_BOOK_BLOCK", f"Bid {limit_price} > 1 - opp_ask ({opp_ask}) - tick"
    elif z_score is None or z_score <= 0:
        gate_status, gate_detail = "SPOT_BOOK_MISMATCH", "Binance spot disagrees with book favored side"
    elif net_edge_cents is None or Decimal(str(p_model)) - limit_price < FAIR_VALUE_MIN_EDGE:
        gate_status, gate_detail = "EDGE_LOW", f"Edge {net_edge_cents:.2f}¢ < {float(FAIR_VALUE_MIN_EDGE * 100):.1f}¢"

    return {
        "asset": asset,
        "window_id": window_id,
        "spot_mid": str(spot) if spot is not None else None,
        "spot_age_ms": spot_age_ms,
        "s0": str(s0) if s0 is not None else None,
        "move_bps": move_bps,
        "flat_strike_blocked": flat_blocked,
        "flat_strike_threshold_bps": float(FLAT_STRIKE_MIN_MOVE * Decimal("10000")),
        "sigma_1m_bps": sigma_1m_bps,
        "sigma_floor_bps": MIN_SIGMA_1M * 10_000.0,
        "favored_side": calc_side.value if calc_side is not None else None,
        "best_bid": float(best_bid) if best_bid is not None else None,
        "best_ask": float(fav_ask) if fav_ask is not None else None,
        "opp_ask": float(opp_ask) if opp_ask is not None else None,
        "spread": float(spread) if spread is not None else None,
        "book_age_ms": book_age_ms,
        "limit_price": str(effective_limit) if effective_limit is not None else None,
        "p_model": p_model,
        "z_score": z_score,
        "net_edge_cents": net_edge_cents,
        "edge_threshold_cents": float(FAIR_VALUE_MIN_EDGE * 100),
        "adverse_bps": adverse_bps,
        "adverse_threshold_bps": float(ADVERSE_MOVE_THRESHOLD * Decimal("10000")),
        "adverse_tripped": adverse_tripped,
        "order_status": order_status,
        "ttl_ms": MAX_QUOTE_TTL_MS,
        "ttl_remaining_ms": ttl_remaining_ms,
        "gate_status": gate_status,
        "gate_detail": gate_detail,
    }


def write_telemetry(
    path: Path,
    *,
    engine: Any,
    heartbeat: Any,
    db: Any,
    now_ms: int,
    stopped: bool = False,
) -> None:
    """Atomically write live telemetry JSON next to SQLite; never raises."""
    try:
        if not path.parent.exists():
            return
        sess = session_state(now_ms)
        risk_state = db.get_risk_state() if hasattr(db, "get_risk_state") else None
        kill_latched = bool(risk_state and risk_state.killswitch_latched)
        active_pos_assets = (
            set(db.active_position_assets()) if hasattr(db, "active_position_assets") else set()
        )
        exposure_slots = (
            set(db.exposure_slots()) if hasattr(db, "exposure_slots") else set()
        )

        spot_ts_values = list((getattr(engine, "spot_ts_ms", {}) or {}).values())
        book_ts_values = list((getattr(engine, "book_ts_ms", {}) or {}).values())
        binance_last_ms = max(spot_ts_values) if spot_ts_values else None
        poly_last_ms = max(book_ts_values) if book_ts_values else None
        risk_last_ms = getattr(engine, "_last_risk_ms", None)
        risk_ok = bool(getattr(engine, "last_risk_ok", False))

        hb_last_ms = getattr(heartbeat, "last_success_ms", None) if heartbeat is not None else None
        hb_failures = int(getattr(heartbeat, "consecutive_failures", 0) or 0) if heartbeat is not None else 0
        hb_healthy_fn = getattr(heartbeat, "is_healthy", None)
        hb_healthy = bool(hb_healthy_fn(now_ms)) if callable(hb_healthy_fn) else False

        latest_snap = getattr(engine, "latest_snapshot", None)
        payload: dict[str, Any] = {
            "ts_ms": int(now_ms),
            "pid": os.getpid(),
            "stopped": bool(stopped),
            "heartbeat": {
                "healthy": hb_healthy and not stopped,
                "last_success_ms": int(hb_last_ms) if hb_last_ms is not None else None,
                "consecutive_failures": hb_failures,
            },
            "feeds": {
                "binance_last_ms": int(binance_last_ms) if binance_last_ms is not None else None,
                "polymarket_last_ms": int(poly_last_ms) if poly_last_ms is not None else None,
                "risk_last_ms": int(risk_last_ms) if risk_last_ms else None,
                "risk_ok": risk_ok,
            },
            "exposure": {
                "slots_used": len(exposure_slots),
                "slots_max": 3,
                "assets": sorted(exposure_slots),
            },
            "equity": (
                {
                    "spendable_pusd_micro": latest_snap.spendable_pusd_micro,
                    "open_order_collateral_micro": latest_snap.open_order_collateral_micro,
                    "active_position_cost_micro": latest_snap.active_position_cost_micro,
                    "unredeemed_winning_payouts_micro": latest_snap.unredeemed_winning_payouts_micro,
                    "total_live_equity_micro": latest_snap.total_equity_micro,
                }
                if latest_snap is not None
                else None
            ),
            "radar": {
                asset: _asset_telemetry(
                    asset,
                    engine=engine,
                    db=db,
                    now_ms=now_ms,
                    kill_latched=kill_latched,
                    entries_allowed=sess.entries_allowed,
                    session_reason=sess.reason,
                    active_pos_assets=active_pos_assets,
                    slots_used=len(exposure_slots),
                )
                for asset in ALLOWED_ASSETS
            },
        }
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload, separators=(",", ":"), default=str))
        tmp.replace(path)
    except Exception:
        return
