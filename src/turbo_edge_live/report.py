"""Human-readable and JSON reporting from the SQLite state database."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from typing import Any

from turbo_edge_live.db import Database
from turbo_edge_live.money import format_usdc


def build_report(db: Database, *, now_ms: int | None = None, limit: int = 20) -> dict[str, Any]:
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    counts = db.summary_counts()
    risk = db.get_risk_state()
    active_positions = db.active_positions()
    active_cost = db.active_position_cost_micro()
    unredeemed = db.unredeemed_winning_payouts_micro()
    orders = db.list_orders(limit=int(limit))
    fills = db.list_fills(limit=int(limit))
    settlements = db.list_settlements(limit=int(limit))
    working = db.list_working_orders()
    events = db.recent_events(limit=int(limit))
    return {
        "generated_ts_ms": now,
        "counts": counts,
        "risk": (
            {
                "high_water_mark_micro": risk.high_water_mark_micro,
                "high_water_mark_usdc": format_usdc(risk.high_water_mark_micro),
                "kill_floor_micro": risk.kill_floor_micro,
                "kill_floor_usdc": format_usdc(risk.kill_floor_micro),
                "killswitch_latched": risk.killswitch_latched,
                "killswitch_reason": risk.killswitch_reason,
                "killswitch_ts": risk.killswitch_ts,
                "updated_ts": risk.updated_ts,
            }
            if risk is not None
            else None
        ),
        "active_position_cost_micro": active_cost,
        "active_position_cost_usdc": format_usdc(active_cost),
        "unredeemed_winning_payouts_micro": unredeemed,
        "unredeemed_winning_payouts_usdc": format_usdc(unredeemed),
        "active_positions": [
            {
                "id": p.id,
                "window_id": p.window_id,
                "asset": p.asset,
                "side": p.side.value,
                "token_id": p.token_id,
                "shares": str(p.shares),
                "cost_micro": p.cost_micro,
                "cost_usdc": format_usdc(p.cost_micro),
                "opened_ts_ms": p.opened_ts_ms,
            }
            for p in active_positions
        ],
        "working_orders": [
            {
                "order_id": o.order_id,
                "exchange_order_id": o.exchange_order_id,
                "window_id": o.window_id,
                "asset": o.asset,
                "side": o.side.value,
                "limit_price": str(o.limit_price),
                "shares": o.shares,
                "filled_shares": str(o.filled_shares),
                "status": o.status.value,
                "placed_ts_ms": o.placed_ts_ms,
            }
            for o in working
        ],
        "recent_orders": [
            {
                "order_id": o.order_id,
                "window_id": o.window_id,
                "asset": o.asset,
                "side": o.side.value,
                "limit_price": str(o.limit_price),
                "shares": o.shares,
                "filled_shares": str(o.filled_shares),
                "filled_cost_micro": o.filled_cost_micro,
                "status": o.status.value,
                "placed_ts_ms": o.placed_ts_ms,
                "cancel_reason": o.cancel_reason,
                "reject_reason": o.reject_reason,
            }
            for o in orders
        ],
        "recent_fills": [
            {
                "id": f.id,
                "order_id": f.order_id,
                "window_id": f.window_id,
                "asset": f.asset,
                "side": f.side.value,
                "price": str(f.price),
                "shares": str(f.shares),
                "notional_micro": f.notional_micro,
                "notional_usdc": format_usdc(f.notional_micro),
                "filled_ts_ms": f.filled_ts_ms,
                "markout_10s_mid": str(f.markout_10s_mid) if f.markout_10s_mid is not None else None,
                "markout_30s_mid": str(f.markout_30s_mid) if f.markout_30s_mid is not None else None,
            }
            for f in fills
        ],
        "recent_settlements": [
            {
                "id": s.id,
                "window_id": s.window_id,
                "asset": s.asset,
                "winning_side": s.winning_side.value,
                "payout_micro": s.payout_micro,
                "payout_usdc": format_usdc(s.payout_micro),
                "cost_micro": s.cost_micro,
                "cost_usdc": format_usdc(s.cost_micro),
                "realized_pnl_micro": s.realized_pnl_micro,
                "realized_pnl_usdc": format_usdc(s.realized_pnl_micro),
                "settled_ts_ms": s.settled_ts_ms,
                "condition_id": s.condition_id,
                "redeemed_ts_ms": s.redeemed_ts_ms,
                "redeem_tx_hash": s.redeem_tx_hash,
                "redeem_attempts": s.redeem_attempts,
                "last_redeem_error": s.last_redeem_error,
            }
            for s in settlements
        ],
        "recent_events": events,
    }


def render_report(db: Database, *, now_ms: int | None = None, limit: int = 20) -> str:
    data = build_report(db, now_ms=now_ms, limit=limit)
    lines: list[str] = []
    lines.append("turbo-edge-live report")
    lines.append(f"generated_ts_ms: {data['generated_ts_ms']}")
    counts = data["counts"]
    lines.append(
        "counts: "
        + ", ".join(f"{key}={value}" for key, value in counts.items())
    )
    risk = data["risk"]
    if risk is None:
        lines.append("risk: <uninitialized>")
    else:
        lines.append(
            "risk: "
            f"hwm={risk['high_water_mark_usdc']} ({risk['high_water_mark_micro']} micro), "
            f"kill_floor={risk['kill_floor_usdc']} ({risk['kill_floor_micro']} micro), "
            f"latched={risk['killswitch_latched']}, reason={risk['killswitch_reason']}"
        )
    lines.append(
        "db_equity_components: "
        f"active_position_cost={data['active_position_cost_usdc']} "
        f"({data['active_position_cost_micro']} micro), "
        f"unredeemed_winning_payouts={data['unredeemed_winning_payouts_usdc']} "
        f"({data['unredeemed_winning_payouts_micro']} micro)"
    )
    lines.append("")
    lines.append("working orders:")
    if not data["working_orders"]:
        lines.append("  none")
    for order in data["working_orders"]:
        lines.append(
            f"  {order['order_id']} {order['asset']} {order['side']} "
            f"price={order['limit_price']} filled={order['filled_shares']}/{order['shares']} "
            f"status={order['status']} window={order['window_id']}"
        )
    lines.append("")
    lines.append("active positions:")
    if not data["active_positions"]:
        lines.append("  none")
    for position in data["active_positions"]:
        lines.append(
            f"  {position['asset']} {position['side']} shares={position['shares']} "
            f"cost={position['cost_usdc']} token={position['token_id']}"
        )
    lines.append("")
    lines.append("recent fills:")
    if not data["recent_fills"]:
        lines.append("  none")
    for fill in data["recent_fills"]:
        lines.append(
            f"  #{fill['id']} {fill['asset']} {fill['side']} price={fill['price']} "
            f"shares={fill['shares']} notional={fill['notional_usdc']} "
            f"markout10={fill['markout_10s_mid']} markout30={fill['markout_30s_mid']}"
        )
    lines.append("")
    lines.append("recent settlements:")
    if not data["recent_settlements"]:
        lines.append("  none")
    for settlement in data["recent_settlements"]:
        lines.append(
            f"  #{settlement['id']} {settlement['asset']} winner={settlement['winning_side']} "
            f"cost={settlement['cost_usdc']} payout={settlement['payout_usdc']} "
            f"pnl={settlement['realized_pnl_usdc']} redeemed={settlement['redeemed_ts_ms']} "
            f"tx={settlement['redeem_tx_hash']}"
        )
    lines.append("")
    lines.append("recent events:")
    if not data["recent_events"]:
        lines.append("  none")
    for event in data["recent_events"]:
        lines.append(f"  [{event['ts_ms']}] {event['kind']} {json.dumps(event['payload'], default=str)}")
    return "\n".join(lines)


def report_json(db: Database, *, now_ms: int | None = None, limit: int = 20) -> str:
    return json.dumps(
        build_report(db, now_ms=now_ms, limit=limit), indent=2, sort_keys=True, default=str
    )


# Retain a tiny helper for callers/tests that want plain dictionary conversion of dataclasses.
def dataclass_dict(value: Any) -> dict[str, Any]:
    return asdict(value)


__all__ = ["build_report", "dataclass_dict", "render_report", "report_json"]
