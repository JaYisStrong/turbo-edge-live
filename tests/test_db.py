from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from tests.conftest import make_window
from turbo_edge_live.db import Database, micro_from_usd
from turbo_edge_live.domain import OrderStatus, Side


def _insert_order(
    db: Database,
    order_id: str,
    *,
    asset: str = "DOGE",
    status: OrderStatus = OrderStatus.OPEN,
    window_id: str = "w1",
    token_id: str = "tok",
    client_order_id: str | None = None,
    exchange_order_id: str | None = None,
    now: int = 1000,
    entry_spot_mid: Decimal | None = Decimal("100"),
):
    return db.insert_order(
        order_id=order_id,
        client_order_id=client_order_id or f"client-{order_id}",
        exchange_order_id=exchange_order_id,
        window_id=window_id,
        asset=asset,
        token_id=token_id,
        side=Side.UP,
        limit_price=Decimal("0.45"),
        shares=5,
        status=status,
        placed_ts_ms=now,
        entry_spot_mid=entry_spot_mid,
        signal_json="{}",
        now_ms=now,
    )


def test_database_init_and_events(db: Database, tmp_path: Path) -> None:
    mode = db.conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert str(mode).lower() == "wal"
    assert db.get_risk_state() is None
    db.add_event("alpha", {"x": 1}, 100)
    db.add_event("beta", None, 200)
    db.conn.execute(
        "INSERT INTO events(ts_ms, kind, payload_json) VALUES (?, ?, ?)",
        (300, "broken", "{bad"),
    )
    db.conn.commit()
    events = db.recent_events()
    assert [e["kind"] for e in events] == ["broken", "beta", "alpha"]
    assert events[0]["payload"] == {}
    assert events[1]["payload"] == {}
    assert events[2]["payload"] == {"x": 1}
    assert len(db.recent_events(limit=1)) == 1
    assert micro_from_usd("1.5") == 1_500_000
    nested = Database(tmp_path / "nested" / "dir" / "db.sqlite")
    nested.close()


def test_risk_state_lifecycle(db: Database) -> None:
    state = db.insert_risk_state(50_000_000, updated_ts=10)
    assert state.high_water_mark_micro == 50_000_000
    assert state.kill_floor_micro == 40_000_000
    assert not state.killswitch_latched
    # ON CONFLICT DO NOTHING preserves existing row
    again = db.insert_risk_state(90_000_000, updated_ts=20)
    assert again.high_water_mark_micro == 50_000_000
    updated = db.update_risk_state(
        high_water_mark_micro=55_000_000,
        kill_floor_micro=45_000_000,
        killswitch_latched=True,
        killswitch_reason="drawdown",
        killswitch_ts=30,
        updated_ts=30,
    )
    assert updated.killswitch_latched
    assert updated.killswitch_reason == "drawdown"
    assert updated.killswitch_ts == 30
    reset = db.reset_killswitch(40)
    assert not reset.killswitch_latched
    assert reset.killswitch_reason is None
    assert reset.killswitch_ts is None
    assert reset.high_water_mark_micro == 55_000_000
    assert reset.kill_floor_micro == 45_000_000
    assert reset.updated_ts == 40
    assert db.recent_events(1)[0]["kind"] == "killswitch_reset"
    # explicit floor override
    db2 = Database(":memory:")
    st = db2.insert_risk_state(10, updated_ts=1, kill_floor_micro=-5)
    assert st.kill_floor_micro == -5
    db2.close()
    # reset on empty inserts bootstrap state
    db3 = Database(":memory:")
    r = db3.reset_killswitch(50)
    assert r.high_water_mark_micro == 0 and r.updated_ts == 50
    db3.close()


def test_windows_and_settlement_queries(db: Database) -> None:
    w1 = make_window("DOGE", 1000)
    w2 = make_window("SOL", 2000)
    saved = db.upsert_window(w1, 1100)
    assert saved.window_id == w1.window_id and saved.updated_ts == 1100
    assert saved.asset == w1.asset and saved.t_start == w1.t_start
    db.upsert_window(w2, 2100)
    db.set_window_strike(w1.window_id, Decimal("123.45"), 1200)
    loaded = db.get_window(w1.window_id)
    assert loaded is not None and loaded.open_strike == Decimal("123.45")
    assert db.get_window("missing") is None
    # SQL null strike and empty resolution are handled
    raw = db.conn.execute(
        "UPDATE windows SET resolution_side = NULL, resolved_ts = NULL WHERE window_id = ?",
        (w1.window_id,),
    )
    db.conn.commit()
    assert raw.rowcount == 1
    db.resolve_window(w1.window_id, Side.UP, 2000)
    db.resolve_window(w1.window_id, Side.DOWN, 2500)  # only if resolution null
    loaded = db.get_window(w1.window_id)
    assert loaded.resolution_side is Side.UP and loaded.resolved_ts == 2000
    # needs settlement requires active position and end <= now and unresolved
    assert db.windows_needing_settlement(900_000) == []
    db.add_position_fill(
        window_id=w2.window_id, asset="SOL", token_id=w2.up_token_id, side=Side.UP,
        shares=Decimal("5"), cost_micro=2_250_000, ts_ms=2100,
    )
    assert db.windows_needing_settlement(w2.t_end_ms - 1) == []
    assert [w.window_id for w in db.windows_needing_settlement(w2.t_end_ms)] == [w2.window_id]
    assert [w.window_id for w in db.list_windows()] == [w2.window_id, w1.window_id]
    assert len(db.list_windows(limit=1)) == 1


def test_window_upsert_preserves_condition_and_strike_and_reads_nulls(db: Database) -> None:
    w = make_window("DOGE", 1000, condition_id="0x" + "ab" * 32)
    db.upsert_window(w, 1000)
    db.set_window_strike(w.window_id, Decimal("99.5"), 1100)
    # incoming empty condition/strike must preserve values
    from dataclasses import replace

    incoming = replace(w, condition_id="", open_strike=None)
    loaded = db.upsert_window(incoming, 1200)
    assert loaded.condition_id == "0x" + "ab" * 32
    assert loaded.open_strike == Decimal("99.5")
    # window with None strike and no resolution representation
    w2 = make_window("XRP", 2000)
    loaded2 = db.upsert_window(w2, 2000)
    assert loaded2.open_strike is None
    assert loaded2.resolution_side is None
    assert loaded2.resolved_ts is None
    # force open_strike NULL in row to test fallback mapping
    db.conn.execute("UPDATE windows SET open_strike = NULL WHERE window_id = ?", (w2.window_id,))
    db.conn.commit()
    loaded3 = db.get_window(w2.window_id)
    assert loaded3 is not None and loaded3.condition_id == w2.condition_id and loaded3.open_strike is None


def test_order_lifecycle_and_queries(db: Database) -> None:
    with pytest.raises(ValueError, match="exactly 5 shares"):
        db.insert_order(
            order_id="bad", client_order_id="c", exchange_order_id=None, window_id="w",
            asset="DOGE", token_id="t", side=Side.UP, limit_price=Decimal("0.5"),
            shares=6, status=OrderStatus.POSTING, placed_ts_ms=1,
            entry_spot_mid=None, signal_json="{}", now_ms=1,
        )
    o1 = _insert_order(db, "o1", status=OrderStatus.POSTING, now=100, entry_spot_mid=None)
    assert o1.status is OrderStatus.POSTING and o1.entry_spot_mid is None
    _insert_order(db, "o2", asset="SOL", status=OrderStatus.OPEN, now=200, exchange_order_id="ex2")
    _insert_order(db, "o3", status=OrderStatus.FILLED, now=300)
    _insert_order(db, "o4", status=OrderStatus.UNKNOWN, now=400)
    assert db.get_order("missing") is None
    assert db.find_order_by_exchange_id("o2").order_id == "o2"
    assert db.find_order_by_exchange_id("ex2").order_id == "o2"
    assert db.find_order_by_exchange_id("client-o1").order_id == "o1"
    assert db.find_order_by_exchange_id("none") is None
    assert [o.order_id for o in db.list_working_orders()] == ["o1", "o2", "o4"]
    assert [o.order_id for o in db.list_orders()] == ["o4", "o3", "o2", "o1"]
    assert [o.order_id for o in db.list_orders(statuses=(OrderStatus.OPEN, OrderStatus.FILLED))] == ["o3", "o2"]
    assert [o.order_id for o in db.list_orders(limit=1)] == ["o4"]
    assert [o.order_id for o in db.orders_for_window("w1") if o.asset == "DOGE"] == ["o1", "o3", "o4"]
    db.set_order_status(
        "o1", OrderStatus.CANCELED, 500, cancel_reason="ttl", reject_reason=None,
        exchange_order_id="ex1",
    )
    upd = db.get_order("o1")
    assert upd.status is OrderStatus.CANCELED
    assert upd.cancel_reason == "ttl" and upd.reject_reason is None
    assert upd.exchange_order_id == "ex1" and upd.updated_ts == 500
    # COALESCE preserves reason/exchange when None passed
    db.set_order_status("o1", OrderStatus.REJECTED, 600, reject_reason="bad")
    upd = db.get_order("o1")
    assert upd.cancel_reason == "ttl" and upd.reject_reason == "bad"
    assert upd.exchange_order_id == "ex1"
    db.update_order_fill("o1", Decimal("2.5"), 1_125_000, 700)
    upd = db.get_order("o1")
    assert upd.filled_shares == Decimal("2.5")
    assert upd.filled_cost_micro == 1_125_000
    assert upd.updated_ts == 700


def test_fills_and_markouts(db: Database) -> None:
    fill_id = db.insert_fill(
        order_id="o1", window_id="w1", asset="DOGE", side=Side.UP,
        token_id="tok", price=Decimal("0.45"), shares=Decimal("5"),
        notional_micro=2_250_000, filled_ts_ms=10_000,
    )
    assert db.list_fills()[0].id == fill_id
    assert db.list_fills()[0].markout_10s_mid is None
    assert db.fills_due_for_markout(19_999) == []
    due = db.fills_due_for_markout(20_000)
    assert len(due) == 1
    db.record_markout(fill_id, 10, Decimal("0.46"), 21_000)
    mid = db.list_fills()[0]
    assert mid.markout_10s_mid == Decimal("0.46")
    assert mid.markout_10s_ts_ms == 21_000
    assert db.fills_due_for_markout(20_000) == []
    assert len(db.fills_due_for_markout(40_000)) == 1
    db.record_markout(fill_id, 30, Decimal("0.47"), 41_000)
    done = db.list_fills()[0]
    assert done.markout_30s_mid == Decimal("0.47")
    assert done.markout_30s_ts_ms == 41_000
    assert db.fills_due_for_markout(100_000) == []
    with pytest.raises(ValueError, match="unsupported markout"):
        db.record_markout(fill_id, 15, Decimal("0.5"), 1)


def test_positions_lifecycle_and_exposure(db: Database) -> None:
    w = make_window("DOGE", 1000)
    w2 = make_window("SOL", 2000)
    db.add_position_fill(
        window_id=w.window_id, asset="DOGE", token_id=w.up_token_id, side=Side.UP,
        shares=Decimal("5"), cost_micro=2_250_000, ts_ms=1000,
    )
    db.add_position_fill(
        window_id=w.window_id, asset="DOGE", token_id=w.up_token_id, side=Side.UP,
        shares=Decimal("2"), cost_micro=900_000, ts_ms=1100,
    )
    db.add_position_fill(
        window_id=w2.window_id, asset="SOL", token_id=w2.down_token_id, side=Side.DOWN,
        shares=Decimal("5"), cost_micro=2_000_000, ts_ms=2000,
    )
    active = db.active_positions()
    assert len(active) == 2
    assert active[0].shares == Decimal("7")
    assert active[0].cost_micro == 3_150_000
    assert db.active_position_cost_micro() == 5_150_000
    assert [p.window_id for p in db.active_positions_for_window(w.window_id)] == [w.window_id]
    assert [p.asset for p in db.active_positions_for_asset("DOGE")] == ["DOGE"]
    assert db.active_position_assets() == {"DOGE", "SOL"}
    # working orders exposure
    _insert_order(db, "o1", asset="DOGE", status=OrderStatus.OPEN)
    _insert_order(db, "o2", asset="XRP", status=OrderStatus.UNKNOWN)
    _insert_order(db, "o3", asset="SOL", status=OrderStatus.FILLED)
    assert db.working_assets() == {"DOGE"}
    assert db.asset_has_exposure("DOGE")
    assert db.asset_has_exposure("XRP")
    assert db.asset_has_exposure("SOL")
    assert not db.asset_has_exposure("AVAX")
    assert db.exposure_slots() == {"DOGE", "SOL"}
    counts = db.summary_counts()
    assert counts["orders"] == 3
    assert counts["open_orders"] == 1
    assert counts["active_positions"] == 2
    # close only active positions
    db.close_positions_for_window(w.window_id, {active[0].id: 5_000_000}, 3000)
    closed = db.active_positions_for_window(w.window_id)
    assert closed == []
    all_positions = db.conn.execute("SELECT * FROM positions WHERE window_id = ?", (w.window_id,)).fetchall()
    settled = [p for p in all_positions if p["status"] == "SETTLED"]
    assert len(settled) == 1
    assert settled[0]["settlement_payout_micro"] == 5_000_000
    assert settled[0]["settled_ts_ms"] == 3000
    # closing unknown id has no effect
    db.close_positions_for_window("missing", {999: 1}, 4000)


def test_settlements_and_redemptions(db: Database) -> None:
    s1 = db.insert_settlement(
        window_id="w1", asset="DOGE", winning_side=Side.UP, payout_micro=5_000_000,
        cost_micro=2_250_000, settled_ts_ms=1000, condition_id="0xcond1",
    )
    assert s1.realized_pnl_micro == 2_750_000
    assert s1.condition_id == "0xcond1"
    # duplicate window preserved
    s1b = db.insert_settlement(
        window_id="w1", asset="DOGE", winning_side=Side.DOWN, payout_micro=0,
        cost_micro=1, settled_ts_ms=2000, condition_id="",
    )
    assert s1b.id == s1.id and s1b.winning_side is Side.UP
    s2 = db.insert_settlement(
        window_id="w2", asset="SOL", winning_side=Side.DOWN, payout_micro=0,
        cost_micro=2_000_000, settled_ts_ms=1500, condition_id="",
    )
    assert s2.realized_pnl_micro == -2_000_000
    assert db.get_settlement_by_window("missing") is None
    assert [s.window_id for s in db.list_settlements()] == ["w2", "w1"]
    assert db.unredeemed_winning_payouts_micro() == 5_000_000
    pending = db.pending_redemptions()
    assert [p.id for p in pending] == [s1.id]
    db.mark_redeem_failed(s1.id, "r" * 600)
    s1c = db.get_settlement_by_window("w1")
    assert s1c.redeem_attempts == 1
    assert s1c.last_redeem_error is not None and len(s1c.last_redeem_error) == 500
    assert s1c.redeemed_ts_ms is None
    db.mark_redeemed(s1.id, "0xtx", 3000)
    done = db.get_settlement_by_window("w1")
    assert done.redeemed_ts_ms == 3000
    assert done.redeem_tx_hash == "0xtx"
    assert done.redeem_attempts == 2
    assert done.last_redeem_error is None
    assert db.unredeemed_winning_payouts_micro() == 0
    assert db.pending_redemptions() == []
