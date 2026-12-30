from __future__ import annotations

import sqlite3

from turbo_edge_live.analytics import (
    build_trade_history,
    open_readonly_connection,
    rolling_trade_metrics,
)


def test_build_trade_history_attributes_strategy_and_outcome() -> None:
    settlements = [
        {
            "id": 2,
            "window_id": "w2",
            "asset": "SOL",
            "winning_side": "Down",
            "payout_micro": 5_000_000,
            "cost_micro": 4_400_000,
            "realized_pnl_micro": 600_000,
            "settled_ts_ms": 2000,
            "redeemed_ts_ms": None,
            "redeem_tx_hash": None,
        },
        {
            "id": 1,
            "window_id": "w1",
            "asset": "DOGE",
            "winning_side": "Up",
            "payout_micro": 0,
            "cost_micro": 2_550_000,
            "realized_pnl_micro": -2_550_000,
            "settled_ts_ms": 1000,
            "redeemed_ts_ms": None,
            "redeem_tx_hash": None,
        },
    ]
    orders = [
        {
            "window_id": "w2",
            "strategy": "window_lock",
            "side": "Down",
            "limit_price": "0.88",
            "filled_shares": "5",
            "status": "FILLED",
            "placed_ts_ms": 1500,
            "signal_json": '{"stage":"STAGE_LOCK"}',
        },
        {
            "window_id": "w1",
            "strategy": "",
            "side": "Down",
            "limit_price": "0.51",
            "filled_shares": "5",
            "status": "FILLED",
            "placed_ts_ms": 500,
            "signal_json": '{"stage":"STAGE2","strategy":"fair_value_maker"}',
        },
    ]
    fills = [
        {"window_id": "w2", "side": "Down", "price": "0.88", "shares": "5", "notional_micro": 4_400_000},
        {"window_id": "w1", "side": "Down", "price": "0.51", "shares": "5", "notional_micro": 2_550_000},
    ]

    rows = build_trade_history(settlements, orders, fills)
    assert rows[0]["strategy"] == "window_lock"
    assert rows[0]["outcome"] == "WIN"
    assert rows[0]["entry_side"] == "Down"
    assert rows[0]["entry_price"] == "0.8800"
    assert rows[1]["strategy"] == "fair_value_maker"
    assert rows[1]["outcome"] == "LOSS"
    assert rows[1]["realized_pnl_micro"] == -2_550_000


def test_rolling_trade_metrics_ma_and_win_rate() -> None:
    trades = [
        {"settled_ts_ms": 1, "asset": "DOGE", "strategy": "window_lock", "outcome": "LOSS", "realized_pnl_micro": -1_000_000},
        {"settled_ts_ms": 2, "asset": "DOGE", "strategy": "window_lock", "outcome": "WIN", "realized_pnl_micro": 500_000},
        {"settled_ts_ms": 3, "asset": "XRP", "strategy": "fair_value_maker", "outcome": "WIN", "realized_pnl_micro": 500_000},
    ]
    rows = rolling_trade_metrics(trades, windows=(2, 3))
    assert rows[0]["cum_pnl_usd"] == -1.0
    assert rows[0]["ma2_pnl_usd"] == -1.0
    assert rows[0]["wr2_pct"] == 0.0
    assert rows[1]["cum_pnl_usd"] == -0.5
    assert rows[1]["ma2_pnl_usd"] == -0.25
    assert rows[1]["wr2_pct"] == 50.0
    assert rows[2]["cum_pnl_usd"] == 0.0
    assert rows[2]["ma3_pnl_usd"] == 0.0
    assert rows[2]["wr3_pct"] == 66.66666666666666


def test_build_trade_history_handles_missing_signal_json() -> None:
    settlements = [
        {
            "id": 1,
            "window_id": "w1",
            "asset": "DOGE",
            "winning_side": "Down",
            "payout_micro": 5_000_000,
            "cost_micro": 4_050_000,
            "realized_pnl_micro": 950_000,
            "settled_ts_ms": 1000,
            "redeemed_ts_ms": None,
        }
    ]
    orders = [
        {
            "window_id": "w1",
            "strategy": None,
            "side": "Down",
            "limit_price": "0.81",
            "filled_shares": "5",
            "status": "FILLED",
            "placed_ts_ms": 900,
            "signal_json": None,
        }
    ]
    rows = build_trade_history(settlements, orders, [])
    assert rows[0]["strategy"] == "unknown"
    assert rows[0]["outcome"] == "WIN"
    assert rows[0]["cost_micro"] == 4_050_000


def test_readonly_connection_sees_fresh_committed_rows_without_cache(tmp_path) -> None:
    db_path = tmp_path / "live_edge.db"
    writer = sqlite3.connect(str(db_path))
    writer.execute("PRAGMA journal_mode=WAL;")
    writer.execute("CREATE TABLE settlements(id INTEGER PRIMARY KEY, realized_pnl_micro INTEGER)")
    writer.execute("INSERT INTO settlements(id, realized_pnl_micro) VALUES (1, 100)")
    writer.commit()

    ro1 = open_readonly_connection(db_path)
    rows1 = ro1.execute("SELECT id, realized_pnl_micro FROM settlements ORDER BY id").fetchall()
    ro1.close()
    assert [tuple(r) for r in rows1] == [(1, 100)]

    writer.execute("INSERT INTO settlements(id, realized_pnl_micro) VALUES (2, 250)")
    writer.commit()

    ro2 = open_readonly_connection(db_path)
    rows2 = ro2.execute("SELECT id, realized_pnl_micro FROM settlements ORDER BY id").fetchall()
    ro2.close()
    assert [tuple(r) for r in rows2] == [(1, 100), (2, 250)]

    writer.close()
