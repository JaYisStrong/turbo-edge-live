"""Read-only analytics/view-models for the live dashboard.

SECURITY: This module must NEVER import dotenv, read .env, or touch secrets.
It opens SQLite in strict read-only mode (file:...?mode=ro).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from turbo_edge_live.adverse import ADVERSE_MOVE_THRESHOLD, MAX_QUOTE_TTL_MS
from turbo_edge_live.domain import ALLOWED_ASSETS, WORKING_STATUSES
from turbo_edge_live.money import MICRO, format_usdc, micro_to_usd, order_cost_micro
from turbo_edge_live.strategy import (
    FAIR_VALUE_MIN_EDGE,
    FLAT_STRIKE_MIN_MOVE,
    STAGE_EARLY_MS,
)
from turbo_edge_live.volatility import MIN_SIGMA_1M

KILL_DISTANCE_MICRO = 10_000_000
WINDOW_SECONDS = 900
MANILA_TZ = ZoneInfo("Asia/Manila")
SESSION_OPEN_HOUR = 5
SESSION_OPEN_MINUTE = 30
HEARTBEAT_STALE_MS = 10_000
TELEMETRY_STALE_MS = 12_000

WORKING_STATUS_VALUES = tuple(s.value for s in WORKING_STATUSES)
ACTIVE_EXPOSURE_VALUES = ("POSTING", "OPEN", "CANCEL_PENDING")


def _safe_decimal(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    try:
        dec = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None
    return dec if dec.is_finite() else None


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_json(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value:
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _row_dict(row: sqlite3.Row) -> dict[str, Any]:
    return dict(row)


def open_readonly_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open SQLite strictly read-only. Caller handles missing DB errors."""
    path = Path(db_path)
    uri = f"file:{path.as_posix()}?mode=ro&immutable=0"
    conn = sqlite3.connect(uri, uri=True, timeout=1.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def _load_telemetry(db_path: Path) -> dict[str, Any] | None:
    tpath = db_path.with_suffix(".telemetry.json")
    if not tpath.exists():
        return None
    try:
        raw = tpath.read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ? LIMIT 1",
        (name,),
    ).fetchone()
    return row is not None


def _query_all(
    conn: sqlite3.Connection, sql: str, params: tuple[Any, ...] = ()
) -> list[dict[str, Any]]:
    try:
        rows = conn.execute(sql, params).fetchall()
    except sqlite3.Error:
        return []
    return [_row_dict(r) for r in rows]


def _query_one(
    conn: sqlite3.Connection, sql: str, params: tuple[Any, ...] = ()
) -> dict[str, Any] | None:
    try:
        row = conn.execute(sql, params).fetchone()
    except sqlite3.Error:
        return None
    return _row_dict(row) if row is not None else None


def _scalar(
    conn: sqlite3.Connection, sql: str, params: tuple[Any, ...] = (), default: Any = 0
) -> Any:
    try:
        row = conn.execute(sql, params).fetchone()
    except sqlite3.Error:
        return default
    if row is None or row[0] is None:
        return default
    return row[0]


def _format_micro(micro: int | None) -> str:
    if micro is None:
        return "—"
    return format_usdc(int(micro))


def _now_ms(now_ms: int | None = None) -> int:
    return int(now_ms) if now_ms is not None else int(datetime.now(UTC).timestamp() * 1000)


def _window_bounds(now_ms: int) -> dict[str, Any]:
    now_sec = now_ms // 1000
    t_start = (now_sec // WINDOW_SECONDS) * WINDOW_SECONDS
    t_end = t_start + WINDOW_SECONDS
    elapsed_ms = max(0, now_ms - t_start * 1000)
    remaining_ms = max(0, t_end * 1000 - now_ms)
    stage_start, stage_end = STAGE_EARLY_MS
    in_stage = stage_start <= elapsed_ms <= stage_end
    if elapsed_ms < stage_start:
        stage_progress = 0.0
        stage_label = "PRE-WINDOW"
    elif elapsed_ms > stage_end:
        stage_progress = 1.0
        stage_label = "STAGE CLOSED"
    else:
        stage_progress = (elapsed_ms - stage_start) / (stage_end - stage_start)
        stage_label = "STAGE EARLY"
    return {
        "t_start": t_start,
        "t_end": t_end,
        "elapsed_ms": elapsed_ms,
        "remaining_ms": remaining_ms,
        "remaining_mmss": f"{remaining_ms // 60000:02d}:{(remaining_ms % 60000) // 1000:02d}",
        "window_progress": min(1.0, max(0.0, elapsed_ms / (WINDOW_SECONDS * 1000))),
        "stage_early_in_window": in_stage,
        "stage_early_progress": min(1.0, max(0.0, stage_progress)),
        "stage_label": stage_label,
        "stage_start_s": stage_start // 1000,
        "stage_end_s": stage_end // 1000,
    }


def _manila_session(now_ms: int) -> dict[str, Any]:
    now = datetime.fromtimestamp(now_ms / 1000, tz=UTC).astimezone(MANILA_TZ)
    hm = (now.hour, now.minute)
    if hm < (SESSION_OPEN_HOUR, SESSION_OPEN_MINUTE):
        open_dt = now.replace(
            hour=SESSION_OPEN_HOUR, minute=SESSION_OPEN_MINUTE, second=0, microsecond=0
        )
        remaining = open_dt - now
        status = "BLACKOUT"
        open_now = False
    elif hm >= (23, 59):
        end_dt = now.replace(hour=23, minute=59, second=59, microsecond=0)
        remaining = end_dt - now
        status = "WIND-DOWN"
        open_now = False
    else:
        close = now.replace(hour=23, minute=59, second=0, microsecond=0)
        remaining = close - now
        status = "ACTIVE"
        open_now = True
    secs = max(0, int(remaining.total_seconds()))
    hh = secs // 3600
    mm = (secs % 3600) // 60
    ss = secs % 60
    return {
        "timezone": "Asia/Manila",
        "now_text": now.strftime("%Y-%m-%d %H:%M:%S PHT"),
        "status": status,
        "is_active": open_now,
        "window_text": "05:30–23:59 PHT",
        "blackout_text": "00:00–05:30 PHT",
        "countdown": f"{hh:02d}:{mm:02d}:{ss:02d}",
        "countdown_label": "to session close" if open_now else "to session open",
    }


def _collateral_for_order(row: dict[str, Any]) -> int:
    status = str(row.get("status", ""))
    if status not in WORKING_STATUS_VALUES:
        return 0
    shares = _safe_decimal(row.get("shares")) or Decimal("0")
    filled = _safe_decimal(row.get("filled_shares")) or Decimal("0")
    remaining = shares - filled
    if remaining <= 0:
        return 0
    price = _safe_decimal(row.get("limit_price")) or Decimal("0")
    if price <= 0:
        return 0
    try:
        return order_cost_micro(remaining, price)
    except Exception:
        return int((remaining * price * MICRO).to_integral_value())


def _markout_stats(fills: list[dict[str, Any]]) -> dict[str, Any]:
    def stats_for(horizon: str) -> dict[str, Any]:
        key = f"markout_{horizon}_mid"
        deltas: list[float] = []
        by_asset: dict[str, list[float]] = {a: [] for a in ALLOWED_ASSETS}
        for row in fills:
            mark = _safe_decimal(row.get(key))
            entry = _safe_decimal(row.get("price"))
            if mark is None or entry is None or entry <= 0:
                continue
            delta_cents = float((mark - entry) * 100)
            deltas.append(delta_cents)
            asset = str(row.get("asset", ""))
            by_asset.setdefault(asset, []).append(delta_cents)

        def pack(values: list[float]) -> dict[str, Any]:
            return {
                "count": len(values),
                "avg_cents": (sum(values) / len(values)) if values else None,
                "median_cents": (sorted(values)[len(values) // 2]) if values else None,
                "positive_rate": (
                    sum(1 for v in values if v > 0) / len(values) * 100.0
                )
                if values
                else None,
            }

        out = pack(deltas)
        out["by_asset"] = {a: pack(v) for a, v in by_asset.items() if v or a in ALLOWED_ASSETS}
        return out

    return {"10s": stats_for("10s"), "30s": stats_for("30s")}


def _toxic_flow_verdict(markout: dict[str, Any]) -> dict[str, Any]:
    m10 = markout.get("10s") or {}
    m30 = markout.get("30s") or {}
    n30 = int(m30.get("count") or 0)
    avg10 = m10.get("avg_cents")
    avg30 = m30.get("avg_cents")
    if n30 < 5 or avg30 is None:
        return {
            "status": "CALIBRATING",
            "tone": "cyan",
            "headline": f"Collecting samples ({n30}/5 fills with +30s markout)",
            "detail": "Wait for at least 5 fills before judging live maker flow quality.",
            "avg_10s_cents": avg10,
            "avg_30s_cents": avg30,
            "samples_30s": n30,
        }
    if avg30 >= 1.0:
        return {
            "status": "HEALTHY EDGE",
            "tone": "ok",
            "headline": f"Positive +30s markout ({avg30:+.2f}¢ across {n30} fills)",
            "detail": "Fills are holding value after entry — passive maker edge is surviving.",
            "avg_10s_cents": avg10,
            "avg_30s_cents": avg30,
            "samples_30s": n30,
        }
    if avg30 >= -1.0:
        return {
            "status": "NEUTRAL / NOISE",
            "tone": "warn",
            "headline": f"Flat +30s markout ({avg30:+.2f}¢ across {n30} fills)",
            "detail": "Flow is roughly breakeven after fills; keep watching +30s drift.",
            "avg_10s_cents": avg10,
            "avg_30s_cents": avg30,
            "samples_30s": n30,
        }
    return {
        "status": "TOXIC FLOW WARNING",
        "tone": "bad",
        "headline": f"Negative +30s markout ({avg30:+.2f}¢ across {n30} fills)",
        "detail": "Resting bids are being adversely selected after fill — consider pausing live runs.",
        "avg_10s_cents": avg10,
        "avg_30s_cents": avg30,
        "samples_30s": n30,
    }


def _asset_trade_stats(
    fills: list[dict[str, Any]],
    settlements: list[dict[str, Any]],
    orders: list[dict[str, Any]],
    markout: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    m10_by = (markout or {}).get("10s", {}).get("by_asset", {})
    m30_by = (markout or {}).get("30s", {}).get("by_asset", {})
    rows: list[dict[str, Any]] = []
    for asset in ALLOWED_ASSETS:
        asset_fills = [f for f in fills if f.get("asset") == asset]
        asset_settlements = [s for s in settlements if s.get("asset") == asset]
        asset_orders = [o for o in orders if o.get("asset") == asset]
        gross_notional = sum(_safe_int(f.get("notional_micro")) for f in asset_fills)
        realized_pnl = sum(_safe_int(s.get("realized_pnl_micro")) for s in asset_settlements)
        settled_cost = sum(_safe_int(s.get("cost_micro")) for s in asset_settlements)
        wins = sum(1 for s in asset_settlements if _safe_int(s.get("realized_pnl_micro")) > 0)
        losses = sum(1 for s in asset_settlements if _safe_int(s.get("realized_pnl_micro")) < 0)
        flats = sum(1 for s in asset_settlements if _safe_int(s.get("realized_pnl_micro")) == 0)
        decided = wins + losses
        expectancy = (realized_pnl / len(asset_settlements)) if asset_settlements else None
        roi_pct = (realized_pnl / settled_cost * 100.0) if settled_cost > 0 else None
        rows.append(
            {
                "asset": asset,
                "trades": len(asset_fills),
                "orders": len(asset_orders),
                "settled_windows": len(asset_settlements),
                "wins": wins,
                "losses": losses,
                "flats": flats,
                "win_rate_pct": (wins / decided * 100.0) if decided else None,
                "gross_notional_micro": gross_notional,
                "settled_cost_micro": settled_cost,
                "realized_pnl_micro": realized_pnl,
                "expectancy_micro": int(expectancy) if expectancy is not None else None,
                "roi_pct": roi_pct,
                "avg_markout_10s_cents": (m10_by.get(asset) or {}).get("avg_cents"),
                "avg_markout_30s_cents": (m30_by.get(asset) or {}).get("avg_cents"),
                "fees_micro": 0,
                "rebates_micro": 0,
                "net_pnl_micro": realized_pnl,
            }
        )
    return rows


def _execution_funnel(
    orders: list[dict[str, Any]],
    settlements: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    total_orders = len(orders)
    filled = sum(1 for o in orders if str(o.get("status")) == "FILLED")
    canceled = sum(1 for o in orders if str(o.get("status")) == "CANCELED")
    rejected = sum(1 for o in orders if str(o.get("status")) == "REJECTED")
    working = sum(1 for o in orders if str(o.get("status")) in WORKING_STATUS_VALUES)

    aborts_stale = sum(1 for e in events if e.get("kind") == "entry_aborted_stale_spot")
    aborts_crossed = sum(1 for e in events if e.get("kind") == "entry_aborted_book_crossed")
    aborts_inv = sum(1 for e in events if e.get("kind") == "entry_aborted_cross_book_inversion")
    preflight_err = sum(1 for e in events if e.get("kind") == "entry_preflight_failed")

    wins = sum(1 for s in settlements if _safe_int(s.get("realized_pnl_micro")) > 0)
    losses = sum(1 for s in settlements if _safe_int(s.get("realized_pnl_micro")) < 0)
    decided = wins + losses
    total_pnl = sum(_safe_int(s.get("realized_pnl_micro")) for s in settlements)
    total_cost = sum(_safe_int(s.get("cost_micro")) for s in settlements)
    gross_wins = sum(
        _safe_int(s.get("realized_pnl_micro"))
        for s in settlements
        if _safe_int(s.get("realized_pnl_micro")) > 0
    )
    gross_losses = abs(
        sum(
            _safe_int(s.get("realized_pnl_micro"))
            for s in settlements
            if _safe_int(s.get("realized_pnl_micro")) < 0
        )
    )
    profit_factor = (gross_wins / gross_losses) if gross_losses > 0 else (float("inf") if gross_wins > 0 else None)
    return {
        "orders_placed": total_orders,
        "orders_filled": filled,
        "orders_canceled": canceled,
        "orders_rejected": rejected,
        "orders_working": working,
        "fill_rate_pct": (filled / total_orders * 100.0) if total_orders > 0 else None,
        "cancel_rate_pct": (canceled / total_orders * 100.0) if total_orders > 0 else None,
        "freshness_aborts": aborts_stale + aborts_crossed + aborts_inv,
        "aborts_stale_spot": aborts_stale,
        "aborts_book_crossed": aborts_crossed,
        "aborts_cross_inversion": aborts_inv,
        "preflight_errors": preflight_err,
        "settled_count": len(settlements),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": (wins / decided * 100.0) if decided > 0 else None,
        "total_realized_pnl_micro": total_pnl,
        "total_settled_cost_micro": total_cost,
        "expectancy_micro": int(total_pnl / len(settlements)) if settlements else None,
        "roi_pct": (total_pnl / total_cost * 100.0) if total_cost > 0 else None,
        "profit_factor": profit_factor,
    }


def _latest_signal_by_asset(
    orders: list[dict[str, Any]],
    events: list[dict[str, Any]],
    windows: list[dict[str, Any]],
    now_ms: int,
    *,
    live_radar: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    latest_order: dict[str, dict[str, Any]] = {}
    for row in orders:
        asset = str(row.get("asset", ""))
        if asset not in ALLOWED_ASSETS:
            continue
        prev = latest_order.get(asset)
        if prev is None or _safe_int(row.get("placed_ts_ms")) >= _safe_int(prev.get("placed_ts_ms")):
            latest_order[asset] = row

    latest_window: dict[str, dict[str, Any]] = {}
    for row in windows:
        asset = str(row.get("asset", ""))
        if asset not in ALLOWED_ASSETS:
            continue
        prev = latest_window.get(asset)
        if prev is None or _safe_int(row.get("t_start")) >= _safe_int(prev.get("t_start")):
            latest_window[asset] = row

    out: dict[str, dict[str, Any]] = {}
    for asset in ALLOWED_ASSETS:
        order = latest_order.get(asset)
        window = latest_window.get(asset)
        sig = _safe_json(order.get("signal_json") if order else None)
        if not sig:
            for ev in events:
                payload = (
                    ev.get("payload")
                    if isinstance(ev.get("payload"), dict)
                    else _safe_json(ev.get("payload_json"))
                )
                if str(payload.get("asset")) == asset and (
                    "p_model" in payload or "spot_mid" in payload
                ):
                    sig = payload
                    break

        spot_mid = _safe_decimal(sig.get("spot_mid")) or _safe_decimal(
            order.get("entry_spot_mid") if order else None
        )
        s0 = _safe_decimal(sig.get("s0")) or (
            _safe_decimal(window.get("open_strike")) if window else None
        )
        move_bps = None
        flat = None
        if spot_mid is not None and s0 is not None and s0 > 0:
            move = abs(spot_mid - s0) / s0
            move_bps = float(move * Decimal("10000"))
            flat = move < FLAT_STRIKE_MIN_MOVE

        p_model_f = _safe_float(sig.get("p_model"))
        limit = _safe_decimal(sig.get("limit_price")) or (
            _safe_decimal(order.get("limit_price")) if order else None
        )
        net_edge_cents = None
        if p_model_f is not None and limit is not None:
            net_edge_cents = (p_model_f - float(limit)) * 100.0

        entry_spot = _safe_decimal(order.get("entry_spot_mid")) if order else None
        adverse_bps = None
        adverse = None
        current_spot = spot_mid
        side = str((order or {}).get("side") or sig.get("side") or "")
        if entry_spot is not None and current_spot is not None and entry_spot > 0 and side in ("Up", "Down"):
            if side == "Up":
                adverse_frac = (entry_spot - current_spot) / entry_spot
            else:
                adverse_frac = (current_spot - entry_spot) / entry_spot
            adverse_bps = float(adverse_frac * Decimal("10000"))
            adverse = adverse_frac >= ADVERSE_MOVE_THRESHOLD

        order_status = str((order or {}).get("status") or "NO_ORDER")
        placed_ts = _safe_int((order or {}).get("placed_ts_ms"))
        ttl_remaining_ms = None
        ttl_expired = None
        if placed_ts > 0 and order_status in ("OPEN", "POSTING", "CANCEL_PENDING", "UNKNOWN"):
            age = max(0, now_ms - placed_ts)
            ttl_remaining_ms = max(0, MAX_QUOTE_TTL_MS - age)
            ttl_expired = age >= MAX_QUOTE_TTL_MS

        card: dict[str, Any] = {
            "asset": asset,
            "window": window,
            "order": order,
            "signal": sig,
            "spot_mid": str(spot_mid) if spot_mid is not None else None,
            "s0": str(s0) if s0 is not None else None,
            "move_bps": move_bps,
            "flat_strike_blocked": flat,
            "flat_strike_threshold_bps": float(FLAT_STRIKE_MIN_MOVE * Decimal("10000")),
            "sigma_1m_bps": _safe_float(sig.get("sigma_1m")) * 10_000.0
            if _safe_float(sig.get("sigma_1m")) is not None
            else None,
            "sigma_floor_bps": MIN_SIGMA_1M * 10_000.0,
            "p_model": p_model_f,
            "z_score": _safe_float(sig.get("z")),
            "best_bid": _safe_float(sig.get("best_bid")),
            "best_ask": _safe_float(sig.get("favored_ask")),
            "opp_ask": _safe_float(sig.get("opp_ask")),
            "spread": _safe_float(sig.get("spread")),
            "limit_price": str(limit) if limit is not None else None,
            "net_edge_cents": net_edge_cents,
            "edge_threshold_cents": float(FAIR_VALUE_MIN_EDGE * 100),
            "order_status": order_status,
            "ttl_ms": MAX_QUOTE_TTL_MS,
            "ttl_remaining_ms": ttl_remaining_ms,
            "ttl_expired": ttl_expired,
            "adverse_bps": adverse_bps,
            "adverse_threshold_bps": float(ADVERSE_MOVE_THRESHOLD * Decimal("10000")),
            "adverse_tripped": adverse,
            "side": side or None,
            "gate_status": "DB_ONLY",
            "gate_detail": "Start engine to stream live ticks",
            "is_live": False,
        }

        live = (live_radar or {}).get(asset)
        if isinstance(live, dict):
            card.update(
                {
                    "spot_mid": live.get("spot_mid") or card["spot_mid"],
                    "s0": live.get("s0") or card["s0"],
                    "move_bps": live.get("move_bps") if live.get("move_bps") is not None else card["move_bps"],
                    "flat_strike_blocked": live.get("flat_strike_blocked")
                    if live.get("flat_strike_blocked") is not None
                    else card["flat_strike_blocked"],
                    "sigma_1m_bps": live.get("sigma_1m_bps")
                    if live.get("sigma_1m_bps") is not None
                    else card["sigma_1m_bps"],
                    "p_model": live.get("p_model") if live.get("p_model") is not None else card["p_model"],
                    "z_score": live.get("z_score") if live.get("z_score") is not None else card["z_score"],
                    "best_bid": live.get("best_bid") if live.get("best_bid") is not None else card["best_bid"],
                    "best_ask": live.get("best_ask") if live.get("best_ask") is not None else card["best_ask"],
                    "opp_ask": live.get("opp_ask") if live.get("opp_ask") is not None else card["opp_ask"],
                    "spread": live.get("spread") if live.get("spread") is not None else card["spread"],
                    "limit_price": live.get("limit_price") or card["limit_price"],
                    "net_edge_cents": live.get("net_edge_cents")
                    if live.get("net_edge_cents") is not None
                    else card["net_edge_cents"],
                    "order_status": live.get("order_status") or card["order_status"],
                    "ttl_remaining_ms": live.get("ttl_remaining_ms"),
                    "adverse_bps": live.get("adverse_bps"),
                    "adverse_tripped": live.get("adverse_tripped"),
                    "side": live.get("favored_side") or card["side"],
                    "gate_status": live.get("gate_status") or "LIVE",
                    "gate_detail": live.get("gate_detail") or "",
                    "spot_age_ms": live.get("spot_age_ms"),
                    "book_age_ms": live.get("book_age_ms"),
                    "is_live": True,
                }
            )
        out[asset] = card
    return out


def empty_snapshot(
    db_path: str | Path, now_ms: int | None = None, *, error: str | None = None
) -> dict[str, Any]:
    now = _now_ms(now_ms)
    markout = {
        "10s": {"count": 0, "avg_cents": None, "median_cents": None, "positive_rate": None, "by_asset": {}},
        "30s": {"count": 0, "avg_cents": None, "median_cents": None, "positive_rate": None, "by_asset": {}},
    }
    return {
        "db_path": str(db_path),
        "db_connected": False,
        "db_error": error,
        "now_ms": now,
        "window": _window_bounds(now),
        "session": _manila_session(now),
        "risk": None,
        "starting_equity_micro": None,
        "starting_equity_ts_ms": None,
        "spendable_pusd_micro": None,
        "open_order_collateral_micro": 0,
        "active_position_cost_micro": 0,
        "unredeemed_winning_payouts_micro": 0,
        "total_live_equity_micro": None,
        "positions": [],
        "working_orders": [],
        "orders": [],
        "fills": [],
        "settlements": [],
        "trade_history": [],
        "rolling_trade_metrics": [],
        "events": [],
        "windows": [],
        "markout": markout,
        "toxic_flow": _toxic_flow_verdict(markout),
        "funnel": _execution_funnel([], [], []),
        "asset_stats": _asset_trade_stats([], [], [], markout),
        "radar": _latest_signal_by_asset([], [], [], now),
        "hwm_log": [],
        "engine_health": {
            "status": "OFFLINE",
            "age_ms": None,
            "stopped": False,
            "binance_age_ms": None,
            "polymarket_age_ms": None,
            "rpc_age_ms": None,
            "rpc_ok": False,
            "slots_used": 0,
            "slots_max": 3,
        },
        "heartbeat": {
            "last_heartbeat_ts_ms": None,
            "age_ms": None,
            "healthy": False,
            "status": "NO_DATA",
            "events": [],
        },
        "cancel_breakdown": [],
        "redeem_history": [],
        "trade_tape": [],
    }


def load_snapshot(
    db_path: str | Path, now_ms: int | None = None, *, limit: int = 200
) -> dict[str, Any]:
    now = _now_ms(now_ms)
    path = Path(db_path)
    if not path.exists():
        return empty_snapshot(path, now, error="database not found (waiting for first live run)")

    try:
        conn = open_readonly_connection(path)
    except sqlite3.Error as exc:
        return empty_snapshot(
            path, now, error=f"read-only open failed: {type(exc).__name__}: {exc}"
        )

    try:
        if not _table_exists(conn, "events") and not _table_exists(conn, "risk_state"):
            snap = empty_snapshot(path, now, error="database has no live schema yet")
            snap["db_connected"] = True
            return snap

        telemetry = _load_telemetry(path)
        telem_fresh = False
        telem_age_ms: int | None = None
        telem_stopped = False
        if telemetry is not None:
            telem_ts = _safe_int(telemetry.get("ts_ms"), default=0)
            telem_stopped = bool(telemetry.get("stopped", False))
            if telem_ts > 0:
                telem_age_ms = max(0, now - telem_ts)
                telem_fresh = (not telem_stopped) and (telem_age_ms <= TELEMETRY_STALE_MS)

        risk_row = _query_one(conn, "SELECT * FROM risk_state WHERE id = 1")
        risk = None
        if risk_row:
            risk = {
                "high_water_mark_micro": _safe_int(risk_row.get("high_water_mark_usdc")),
                "kill_floor_micro": _safe_int(risk_row.get("kill_floor_usdc")),
                "killswitch_latched": bool(risk_row.get("killswitch_latched")),
                "killswitch_reason": risk_row.get("killswitch_reason"),
                "killswitch_ts": risk_row.get("killswitch_ts"),
                "updated_ts": _safe_int(risk_row.get("updated_ts")),
            }

        init_ev = _query_one(
            conn,
            "SELECT ts_ms, payload_json FROM events WHERE kind = 'risk_state_initialized' ORDER BY id ASC LIMIT 1",
        )
        starting_equity_micro: int | None = None
        starting_equity_ts_ms: int | None = None
        if init_ev:
            init_payload = _safe_json(init_ev.get("payload_json"))
            val = init_payload.get("total_equity_micro") or init_payload.get("high_water_mark_micro")
            if val is not None:
                starting_equity_micro = _safe_int(val)
                starting_equity_ts_ms = _safe_int(init_ev.get("ts_ms"))

        positions = _query_all(
            conn,
            "SELECT * FROM positions WHERE status = 'ACTIVE' ORDER BY opened_ts_ms DESC, id DESC",
        )
        active_position_cost_micro = int(sum(_safe_int(p.get("cost_micro")) for p in positions))

        working_orders = _query_all(
            conn,
            """
            SELECT * FROM orders
            WHERE status IN ('POSTING','OPEN','CANCEL_PENDING','UNKNOWN')
            ORDER BY placed_ts_ms DESC, rowid DESC
            """,
        )
        orders = _query_all(
            conn,
            "SELECT * FROM orders ORDER BY placed_ts_ms DESC, rowid DESC LIMIT ?",
            (int(limit),),
        )
        fills = _query_all(
            conn,
            "SELECT * FROM fills ORDER BY filled_ts_ms DESC, id DESC LIMIT ?",
            (int(limit),),
        )
        settlements = _query_all(
            conn,
            """
            SELECT s.*, GROUP_CONCAT(DISTINCT o.strategy) AS strategy
            FROM settlements s
            LEFT JOIN orders o ON o.window_id = s.window_id AND o.filled_shares > 0
            GROUP BY s.id
            ORDER BY s.settled_ts_ms DESC, s.id DESC
            LIMIT ?
            """,
            (int(limit),),
        )
        events = _query_all(
            conn,
            "SELECT id, ts_ms, kind, payload_json FROM events ORDER BY id DESC LIMIT ?",
            (int(limit),),
        )
        windows = _query_all(
            conn,
            "SELECT * FROM windows ORDER BY t_start DESC LIMIT ?",
            (int(limit),),
        )

        for ev in events:
            ev["payload"] = _safe_json(ev.get("payload_json"))

        open_order_collateral_micro = int(sum(_collateral_for_order(o) for o in working_orders))
        unredeemed_winning_payouts_micro = int(
            _scalar(
                conn,
                "SELECT COALESCE(SUM(payout_micro), 0) FROM settlements WHERE payout_micro > 0 AND redeemed_ts_ms IS NULL",
                default=0,
            )
        )

        spendable_pusd_micro = None
        if telem_fresh and isinstance(telemetry.get("equity"), dict):
            eq_t = telemetry["equity"]
            if eq_t.get("spendable_pusd_micro") is not None:
                spendable_pusd_micro = _safe_int(eq_t.get("spendable_pusd_micro"))
        if spendable_pusd_micro is None:
            for ev in events:
                payload = ev.get("payload") or {}
                for key in (
                    "spendable_pusd_micro",
                    "onchain_pusd_micro",
                    "balance_micro",
                    "spendable_micro",
                ):
                    if key in payload:
                        spendable_pusd_micro = _safe_int(payload.get(key))
                        break
                if spendable_pusd_micro is not None:
                    break

        total_live_equity_micro = None
        if spendable_pusd_micro is not None:
            total_live_equity_micro = (
                int(spendable_pusd_micro)
                + open_order_collateral_micro
                + active_position_cost_micro
                + unredeemed_winning_payouts_micro
            )

        if starting_equity_micro is None and risk is not None:
            starting_equity_micro = risk["high_water_mark_micro"]

        cancel_rows = _query_all(
            conn,
            """
            SELECT COALESCE(cancel_reason, reject_reason, 'unknown') AS reason, COUNT(*) AS n
            FROM orders
            WHERE cancel_reason IS NOT NULL OR reject_reason IS NOT NULL OR status IN ('CANCELED','REJECTED')
            GROUP BY COALESCE(cancel_reason, reject_reason, 'unknown')
            ORDER BY n DESC
            """,
        )
        cancel_breakdown = [
            {"reason": str(r.get("reason") or "unknown"), "count": _safe_int(r.get("n"))}
            for r in cancel_rows
        ]

        hwm_kinds = {
            "risk_state_initialized",
            "killswitch_latched",
            "killswitch_reset",
            "risk_hwm_ratchet",
            "risk_snapshot",
        }
        hwm_log = [
            ev
            for ev in events
            if str(ev.get("kind", "")) in hwm_kinds
            or any(tag in str(ev.get("kind", "")).lower() for tag in ("kill", "hwm", "risk"))
        ][:50]

        heartbeat_events = [
            ev for ev in events if "heartbeat" in str(ev.get("kind", "")).lower()
        ]
        last_hb = heartbeat_events[0] if heartbeat_events else None
        last_hb_ts = _safe_int(last_hb.get("ts_ms")) if last_hb else None
        if telemetry is not None and isinstance(telemetry.get("heartbeat"), dict):
            t_hb_ts = telemetry["heartbeat"].get("last_success_ms")
            if t_hb_ts is not None and (last_hb_ts is None or int(t_hb_ts) >= last_hb_ts):
                last_hb_ts = int(t_hb_ts)
        hb_age = max(0, now - last_hb_ts) if last_hb_ts else None
        hb_healthy = (
            hb_age is not None and hb_age <= HEARTBEAT_STALE_MS and not telem_stopped
        )
        if last_hb_ts is None:
            hb_status = "NO_DATA"
        elif hb_healthy:
            hb_status = "HEALTHY"
        else:
            hb_status = "STALE"

        feeds_t = (telemetry or {}).get("feeds") or {}
        exp_t = (telemetry or {}).get("exposure") or {}
        bin_ms = feeds_t.get("binance_last_ms")
        poly_ms = feeds_t.get("polymarket_last_ms")
        rpc_ms = feeds_t.get("risk_last_ms")
        if telem_fresh:
            eng_status = "RUNNING"
        elif telem_stopped:
            eng_status = "STOPPED"
        elif telemetry is not None:
            eng_status = "STALE"
        else:
            eng_status = "DB_ONLY"

        engine_health = {
            "status": eng_status,
            "age_ms": telem_age_ms,
            "stopped": telem_stopped,
            "binance_age_ms": max(0, now - int(bin_ms)) if bin_ms else None,
            "polymarket_age_ms": max(0, now - int(poly_ms)) if poly_ms else None,
            "rpc_age_ms": max(0, now - int(rpc_ms)) if rpc_ms else None,
            "rpc_ok": bool(feeds_t.get("risk_ok", False)) and telem_fresh,
            "slots_used": _safe_int(exp_t.get("slots_used"), default=len({p.get("asset") for p in positions} | {o.get("asset") for o in working_orders})),
            "slots_max": _safe_int(exp_t.get("slots_max"), default=3),
        }

        redeem_history = _query_all(
            conn,
            """
            SELECT s.id, s.window_id, s.asset, s.winning_side, s.payout_micro, s.cost_micro, s.realized_pnl_micro,
                   s.settled_ts_ms, s.condition_id, s.redeemed_ts_ms, s.redeem_tx_hash, s.redeem_attempts, s.last_redeem_error,
                   GROUP_CONCAT(DISTINCT o.strategy) AS strategy
            FROM settlements s
            LEFT JOIN orders o ON o.window_id = s.window_id AND o.filled_shares > 0
            GROUP BY s.id
            ORDER BY COALESCE(s.redeemed_ts_ms, s.settled_ts_ms) DESC, s.id DESC
            LIMIT ?
            """,
            (int(limit),),
        )

        markout = _markout_stats(fills)
        toxic_flow = _toxic_flow_verdict(markout)
        funnel = _execution_funnel(orders, settlements, events)
        asset_stats = _asset_trade_stats(fills, settlements, orders, markout)
        live_radar = telemetry.get("radar") if telem_fresh and isinstance(telemetry, dict) else None
        radar = _latest_signal_by_asset(orders, events, windows, now, live_radar=live_radar)

        tape = [
            {
                "placed_ts_ms": o.get("placed_ts_ms"),
                "asset": o.get("asset"),
                "side": o.get("side"),
                "status": o.get("status"),
                "limit_price": o.get("limit_price"),
                "shares": o.get("shares"),
                "filled_shares": o.get("filled_shares"),
                "filled_cost_micro": o.get("filled_cost_micro"),
                "window_id": o.get("window_id"),
                "order_id": o.get("order_id"),
                "cancel_reason": o.get("cancel_reason"),
                "reject_reason": o.get("reject_reason"),
            }
            for o in orders[:150]
        ]

        return {
            "db_path": str(path),
            "db_connected": True,
            "db_error": None,
            "now_ms": now,
            "window": _window_bounds(now),
            "session": _manila_session(now),
            "risk": risk,
            "starting_equity_micro": starting_equity_micro,
            "starting_equity_ts_ms": starting_equity_ts_ms,
            "spendable_pusd_micro": spendable_pusd_micro,
            "open_order_collateral_micro": open_order_collateral_micro,
            "active_position_cost_micro": active_position_cost_micro,
            "unredeemed_winning_payouts_micro": unredeemed_winning_payouts_micro,
            "total_live_equity_micro": total_live_equity_micro,
            "positions": positions,
            "working_orders": working_orders,
            "orders": orders,
            "fills": fills,
            "settlements": settlements,
            "events": events,
            "windows": windows,
            "markout": markout,
            "toxic_flow": toxic_flow,
            "funnel": funnel,
            "asset_stats": asset_stats,
            "radar": radar,
            "hwm_log": hwm_log,
            "engine_health": engine_health,
            "heartbeat": {
                "last_heartbeat_ts_ms": last_hb_ts,
                "age_ms": hb_age,
                "healthy": hb_healthy,
                "status": hb_status,
                "events": heartbeat_events[:20],
            },
            "cancel_breakdown": cancel_breakdown,
            "redeem_history": redeem_history,
            "trade_tape": tape,
            "trade_history": build_trade_history(settlements, orders, fills),
            "rolling_trade_metrics": rolling_trade_metrics(list(reversed(build_trade_history(settlements, orders, fills)))),
        }
    finally:
        conn.close()


def _infer_strategy_from_order(order: dict[str, Any] | None) -> str:
    if not order:
        return "unknown"
    raw = str(order.get("strategy") or "").strip()
    if raw in {"window_lock", "fair_value_maker"}:
        return raw
    sig = order.get("signal_json")
    if isinstance(sig, str):
        sig = _safe_json(sig)
    if isinstance(sig, dict):
        stage = str(sig.get("stage") or "").strip()
        strategy = str(sig.get("strategy") or "").strip()
        if strategy in {"window_lock", "fair_value_maker"}:
            return strategy
        if stage == "STAGE_LOCK":
            return "window_lock"
        if stage in {"STAGE1", "STAGE2"}:
            return "fair_value_maker"
    return "unknown"


def build_trade_history(
    settlements: list[dict[str, Any]],
    orders: list[dict[str, Any]],
    fills: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    fills = fills or []
    fills_by_window: dict[str, list[dict[str, Any]]] = {}
    for f in fills:
        wid = str(f.get("window_id") or "")
        if wid:
            fills_by_window.setdefault(wid, []).append(f)

    orders_by_window: dict[str, list[dict[str, Any]]] = {}
    for o in orders:
        wid = str(o.get("window_id") or "")
        if not wid:
            continue
        filled = _safe_decimal(o.get("filled_shares"))
        status = str(o.get("status") or "")
        if (filled is None or filled <= 0) and status not in {"FILLED", "PARTIAL"}:
            continue
        orders_by_window.setdefault(wid, []).append(o)

    out: list[dict[str, Any]] = []
    for s in settlements:
        wid = str(s.get("window_id") or "")
        window_orders = sorted(
            orders_by_window.get(wid, []),
            key=lambda r: _safe_int(r.get("placed_ts_ms")),
            reverse=True,
        )
        primary = window_orders[0] if window_orders else None
        window_fills = fills_by_window.get(wid, [])
        strategy = _infer_strategy_from_order(primary)
        side = str((primary or {}).get("side") or "")
        if not side and window_fills:
            side = str(window_fills[0].get("side") or "")
        shares_dec: Decimal | None = None
        if window_fills:
            total = sum(
                ((_safe_decimal(f.get("shares")) or Decimal("0")) for f in window_fills),
                Decimal("0"),
            )
            if total > 0:
                shares_dec = total
        if shares_dec is None and primary is not None:
            shares_dec = _safe_decimal(primary.get("filled_shares"))
        entry_price: Decimal | None = None
        if window_fills:
            notional = sum(_safe_int(f.get("notional_micro")) for f in window_fills)
            share_total = sum(
                ((_safe_decimal(f.get("shares")) or Decimal("0")) for f in window_fills),
                Decimal("0"),
            )
            if share_total > 0 and notional > 0:
                entry_price = (Decimal(notional) / share_total / MICRO).quantize(Decimal("0.0001"))
        if entry_price is None and primary is not None:
            entry_price = _safe_decimal(primary.get("limit_price"))
        pnl = _safe_int(s.get("realized_pnl_micro"))
        outcome = "WIN" if pnl > 0 else ("LOSS" if pnl < 0 else "FLAT")
        out.append(
            {
                "id": s.get("id"),
                "settled_ts_ms": _safe_int(s.get("settled_ts_ms")),
                "window_id": wid,
                "asset": str(s.get("asset") or ""),
                "entry_side": side,
                "winning_side": str(s.get("winning_side") or ""),
                "entry_price": str(entry_price) if entry_price is not None else None,
                "shares": str(shares_dec) if shares_dec is not None else None,
                "cost_micro": _safe_int(s.get("cost_micro")),
                "payout_micro": _safe_int(s.get("payout_micro")),
                "realized_pnl_micro": pnl,
                "outcome": outcome,
                "strategy": strategy,
                "redeemed": bool(s.get("redeemed_ts_ms")),
                "redeemed_ts_ms": s.get("redeemed_ts_ms"),
                "redeem_tx_hash": s.get("redeem_tx_hash"),
            }
        )
    return out


def rolling_trade_metrics(
    trade_history: list[dict[str, Any]], *, windows: tuple[int, ...] = (5, 10)
) -> list[dict[str, Any]]:
    # trade_history expected oldest->newest
    rows: list[dict[str, Any]] = []
    cum_pnl = 0
    for idx, t in enumerate(trade_history, start=1):
        pnl = _safe_int(t.get("realized_pnl_micro"))
        cum_pnl += pnl
        row: dict[str, Any] = {
            "trade_num": idx,
            "settled_ts_ms": _safe_int(t.get("settled_ts_ms")),
            "asset": str(t.get("asset") or ""),
            "strategy": str(t.get("strategy") or "unknown"),
            "outcome": str(t.get("outcome") or ""),
            "pnl_usd": float(micro_to_usd(pnl)),
            "cum_pnl_usd": float(micro_to_usd(cum_pnl)),
        }
        for w in windows:
            chunk = trade_history[max(0, idx - w):idx]
            if not chunk:
                row[f"ma{w}_pnl_usd"] = None
                row[f"wr{w}_pct"] = None
                continue
            pnls = [_safe_int(x.get("realized_pnl_micro")) for x in chunk]
            wins = sum(1 for x in chunk if str(x.get("outcome")) == "WIN")
            row[f"ma{w}_pnl_usd"] = float(micro_to_usd(int(sum(pnls) / len(pnls))))
            row[f"wr{w}_pct"] = (wins / len(chunk)) * 100.0
        rows.append(row)
    return rows


def equity_curve_points(
    settlements: list[dict[str, Any]], *, starting_equity_micro: int | None = None
) -> list[dict[str, Any]]:
    """Build cumulative realized equity curve from settlements (oldest->newest)."""
    ordered = sorted(
        settlements, key=lambda s: (_safe_int(s.get("settled_ts_ms")), _safe_int(s.get("id")))
    )
    base = int(starting_equity_micro or 0)
    equity = base
    hwm = equity
    points: list[dict[str, Any]] = []
    for s in ordered:
        pnl = _safe_int(s.get("realized_pnl_micro"))
        equity += pnl
        hwm = max(hwm, equity)
        points.append(
            {
                "ts_ms": _safe_int(s.get("settled_ts_ms")),
                "equity_micro": equity,
                "equity_usd": float(micro_to_usd(equity)),
                "hwm_micro": hwm,
                "hwm_usd": float(micro_to_usd(hwm)),
                "kill_floor_micro": hwm - KILL_DISTANCE_MICRO,
                "kill_floor_usd": float(micro_to_usd(hwm - KILL_DISTANCE_MICRO)),
                "asset": s.get("asset"),
                "realized_pnl_micro": pnl,
            }
        )
    return points
