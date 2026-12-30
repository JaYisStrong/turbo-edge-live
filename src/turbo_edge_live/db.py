"""SQLite WAL persistence for live trading state, risk, fills, and settlements."""

from __future__ import annotations

import json
import sqlite3
from decimal import Decimal
from pathlib import Path
from typing import Any

from turbo_edge_live.domain import (
    FillRecord,
    OrderRecord,
    OrderStatus,
    PositionRecord,
    RiskState,
    SettlementRecord,
    Side,
    Stage,
    Strategy,
    Window,
)
from turbo_edge_live.money import ZERO, usd_to_micro

KILL_DISTANCE_MICRO = 10_000_000
VALID_STRATEGIES = frozenset(strategy.value for strategy in Strategy)

ORDERS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    client_order_id TEXT NOT NULL,
    exchange_order_id TEXT,
    window_id TEXT NOT NULL,
    asset TEXT NOT NULL,
    strategy TEXT NOT NULL CHECK (strategy IN ('fair_value_maker', 'window_lock')),
    stage TEXT NOT NULL CHECK (stage IN ('stage_early', 'stage_lock')),
    token_id TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('Up', 'Down')),
    limit_price TEXT NOT NULL,
    shares INTEGER NOT NULL CHECK (shares > 0),
    status TEXT NOT NULL,
    filled_shares TEXT NOT NULL DEFAULT '0',
    filled_cost_micro INTEGER NOT NULL DEFAULT 0,
    placed_ts_ms INTEGER NOT NULL,
    entry_spot_mid TEXT,
    signal_json TEXT NOT NULL DEFAULT '{}',
    cancel_reason TEXT,
    reject_reason TEXT,
    created_ts INTEGER NOT NULL,
    updated_ts INTEGER NOT NULL
);
"""

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS risk_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    high_water_mark_usdc INTEGER NOT NULL,
    kill_floor_usdc INTEGER NOT NULL,
    killswitch_latched INTEGER NOT NULL DEFAULT 0,
    killswitch_reason TEXT,
    killswitch_ts INTEGER,
    updated_ts INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS windows (
    window_id TEXT PRIMARY KEY,
    asset TEXT NOT NULL,
    t_start INTEGER NOT NULL,
    t_end INTEGER NOT NULL,
    slug TEXT NOT NULL,
    up_token_id TEXT NOT NULL,
    down_token_id TEXT NOT NULL,
    condition_id TEXT NOT NULL DEFAULT '',
    open_strike TEXT,
    resolution_side TEXT,
    resolved_ts INTEGER,
    created_ts INTEGER NOT NULL DEFAULT 0,
    updated_ts INTEGER NOT NULL DEFAULT 0
);

{ORDERS_TABLE_SQL}

CREATE TABLE IF NOT EXISTS strategy_breakers (
    strategy TEXT PRIMARY KEY,
    consecutive_losses INTEGER NOT NULL DEFAULT 0,
    halted INTEGER NOT NULL DEFAULT 0,
    halt_reason TEXT,
    updated_ts INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    window_id TEXT NOT NULL,
    asset TEXT NOT NULL,
    side TEXT NOT NULL,
    token_id TEXT NOT NULL,
    price TEXT NOT NULL,
    shares TEXT NOT NULL,
    notional_micro INTEGER NOT NULL,
    filled_ts_ms INTEGER NOT NULL,
    markout_10s_mid TEXT,
    markout_10s_ts_ms INTEGER,
    markout_30s_mid TEXT,
    markout_30s_ts_ms INTEGER,
    created_ts INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    window_id TEXT NOT NULL,
    asset TEXT NOT NULL,
    token_id TEXT NOT NULL,
    side TEXT NOT NULL,
    shares TEXT NOT NULL,
    cost_micro INTEGER NOT NULL,
    opened_ts_ms INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    settlement_payout_micro INTEGER,
    settled_ts_ms INTEGER
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_positions_active_token
    ON positions(window_id, token_id) WHERE status = 'ACTIVE';

CREATE TABLE IF NOT EXISTS settlements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    window_id TEXT NOT NULL UNIQUE,
    asset TEXT NOT NULL,
    winning_side TEXT NOT NULL,
    payout_micro INTEGER NOT NULL,
    cost_micro INTEGER NOT NULL,
    realized_pnl_micro INTEGER NOT NULL,
    settled_ts_ms INTEGER NOT NULL,
    condition_id TEXT NOT NULL DEFAULT '',
    redeemed_ts_ms INTEGER,
    redeem_tx_hash TEXT,
    redeem_attempts INTEGER NOT NULL DEFAULT 0,
    last_redeem_error TEXT
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms INTEGER NOT NULL,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);
CREATE INDEX IF NOT EXISTS idx_orders_window ON orders(window_id);
CREATE INDEX IF NOT EXISTS idx_fills_order ON fills(order_id);
CREATE INDEX IF NOT EXISTS idx_positions_status ON positions(status);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts_ms);
"""


def strategy_from_signal_json(signal_json: str | None) -> str:
    """Return a valid strategy from order signal JSON, defaulting to fair_value_maker."""
    if not signal_json:
        return Strategy.FAIR_VALUE_MAKER.value
    try:
        payload = json.loads(signal_json)
    except (json.JSONDecodeError, TypeError, ValueError):
        return Strategy.FAIR_VALUE_MAKER.value
    if not isinstance(payload, dict):
        return Strategy.FAIR_VALUE_MAKER.value
    value = payload.get("strategy")
    if isinstance(value, str) and value in VALID_STRATEGIES:
        return value
    return Strategy.FAIR_VALUE_MAKER.value


def is_fvm_tp_signal(signal_json: str | None) -> bool:
    """True when an order row is a fair-value-maker take-profit SELL."""
    if not signal_json:
        return False
    try:
        payload = json.loads(signal_json)
    except (json.JSONDecodeError, TypeError, ValueError):
        return False
    return isinstance(payload, dict) and payload.get("fvm_tp") is True


class Database:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, timeout=10.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.initialize()

    def close(self) -> None:
        self.conn.close()

    def initialize(self) -> None:
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self._migrate_orders_schema()

    def _migrate_orders_schema(self) -> None:
        row = self.conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'orders'"
        ).fetchone()
        if row is None or not row["sql"]:
            return
        sql = str(row["sql"])
        if "window_lock" in sql and "stage_lock" in sql and "shares > 0" in sql:
            return
        self.conn.executescript(
            f"""
            ALTER TABLE orders RENAME TO orders_legacy;
            DROP INDEX IF EXISTS idx_orders_status;
            DROP INDEX IF EXISTS idx_orders_window;
            {ORDERS_TABLE_SQL}
            INSERT INTO orders(
                order_id, client_order_id, exchange_order_id, window_id, asset,
                strategy, stage, token_id, side, limit_price, shares, status,
                filled_shares, filled_cost_micro, placed_ts_ms, entry_spot_mid,
                signal_json, cancel_reason, reject_reason, created_ts, updated_ts
            )
            SELECT order_id, client_order_id, exchange_order_id, window_id, asset,
                strategy, stage, token_id, side, limit_price, shares, status,
                filled_shares, filled_cost_micro, placed_ts_ms, entry_spot_mid,
                signal_json, cancel_reason, reject_reason, created_ts, updated_ts
            FROM orders_legacy;
            DROP TABLE orders_legacy;
            CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);
            CREATE INDEX IF NOT EXISTS idx_orders_window ON orders(window_id);
            """
        )
        self.conn.commit()

    # ------------------------------------------------------------------ events
    def add_event(self, kind: str, payload: dict[str, Any] | None, ts_ms: int) -> None:
        self.conn.execute(
            "INSERT INTO events(ts_ms, kind, payload_json) VALUES (?, ?, ?)",
            (int(ts_ms), kind, json.dumps(payload or {}, separators=(",", ":"), default=str)),
        )
        self.conn.commit()

    def recent_events(self, limit: int = 30) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, ts_ms, kind, payload_json FROM events ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            try:
                payload = json.loads(row["payload_json"])
            except json.JSONDecodeError:
                payload = {}
            result.append(
                {"id": row["id"], "ts_ms": row["ts_ms"], "kind": row["kind"], "payload": payload}
            )
        return result

    # --------------------------------------------------------- strategy_breakers
    @staticmethod
    def _row_to_strategy_breaker(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "strategy": row["strategy"],
            "consecutive_losses": int(row["consecutive_losses"]),
            "halted": int(row["halted"]),
            "halt_reason": row["halt_reason"],
            "updated_ts": int(row["updated_ts"]),
        }

    def get_strategy_breaker(self, strategy: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            """
            SELECT strategy, consecutive_losses, halted, halt_reason, updated_ts
            FROM strategy_breakers WHERE strategy = ?
            """,
            (str(strategy),),
        ).fetchone()
        return self._row_to_strategy_breaker(row) if row else None

    def list_strategy_breakers(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT strategy, consecutive_losses, halted, halt_reason, updated_ts
            FROM strategy_breakers ORDER BY strategy ASC
            """
        ).fetchall()
        return [self._row_to_strategy_breaker(row) for row in rows]

    def record_strategy_outcome(
        self, strategy: str, won: bool, now_ms: int
    ) -> dict[str, Any]:
        name = str(strategy)
        current = self.get_strategy_breaker(name)
        losses = int(current["consecutive_losses"]) if current else 0
        halted = int(current["halted"]) if current else 0
        halt_reason = current["halt_reason"] if current else None
        if won:
            losses = 0
        else:
            losses += 1
            if losses >= 3:
                halted = 1
                halt_reason = "3_consecutive_losses"
        self.conn.execute(
            """
            INSERT INTO strategy_breakers(
                strategy, consecutive_losses, halted, halt_reason, updated_ts
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(strategy) DO UPDATE SET
                consecutive_losses = excluded.consecutive_losses,
                halted = excluded.halted,
                halt_reason = excluded.halt_reason,
                updated_ts = excluded.updated_ts
            """,
            (name, losses, halted, halt_reason, int(now_ms)),
        )
        self.conn.commit()
        updated = self.get_strategy_breaker(name)
        assert updated is not None
        return updated

    def reset_strategy_breaker(self, strategy_or_all: str, now_ms: int) -> list[dict[str, Any]]:
        target = str(strategy_or_all)
        if target == "all":
            names = [strategy.value for strategy in Strategy]
            existing = {row["strategy"] for row in self.list_strategy_breakers()}
            names.extend(sorted(existing - set(names)))
        else:
            names = [target]
        for name in names:
            self.conn.execute(
                """
                INSERT INTO strategy_breakers(
                    strategy, consecutive_losses, halted, halt_reason, updated_ts
                ) VALUES (?, 0, 0, NULL, ?)
                ON CONFLICT(strategy) DO UPDATE SET
                    consecutive_losses = 0,
                    halted = 0,
                    halt_reason = NULL,
                    updated_ts = excluded.updated_ts
                """,
                (name, int(now_ms)),
            )
        self.conn.commit()
        self.add_event(
            "strategy_breaker_reset", {"strategy": target, "ts_ms": int(now_ms)}, int(now_ms)
        )
        if target == "all":
            return [row for row in self.list_strategy_breakers() if row["strategy"] in names]
        row = self.get_strategy_breaker(target)
        return [row] if row is not None else []

    # -------------------------------------------------------------- risk_state
    def get_risk_state(self) -> RiskState | None:
        row = self.conn.execute("SELECT * FROM risk_state WHERE id = 1").fetchone()
        if row is None:
            return None
        return RiskState(
            high_water_mark_micro=int(row["high_water_mark_usdc"]),
            kill_floor_micro=int(row["kill_floor_usdc"]),
            killswitch_latched=bool(row["killswitch_latched"]),
            killswitch_reason=row["killswitch_reason"],
            killswitch_ts=row["killswitch_ts"],
            updated_ts=int(row["updated_ts"]),
        )

    def insert_risk_state(
        self, high_water_mark_micro: int, *, updated_ts: int, kill_floor_micro: int | None = None
    ) -> RiskState:
        floor = (
            int(high_water_mark_micro) - KILL_DISTANCE_MICRO
            if kill_floor_micro is None
            else int(kill_floor_micro)
        )
        self.conn.execute(
            """
            INSERT INTO risk_state(
                id, high_water_mark_usdc, kill_floor_usdc, killswitch_latched,
                killswitch_reason, killswitch_ts, updated_ts
            ) VALUES (1, ?, ?, 0, NULL, NULL, ?)
            ON CONFLICT(id) DO NOTHING
            """,
            (int(high_water_mark_micro), floor, int(updated_ts)),
        )
        self.conn.commit()
        state = self.get_risk_state()
        assert state is not None
        return state

    def update_risk_state(
        self,
        *,
        high_water_mark_micro: int,
        kill_floor_micro: int,
        killswitch_latched: bool,
        killswitch_reason: str | None,
        killswitch_ts: int | None,
        updated_ts: int,
    ) -> RiskState:
        self.conn.execute(
            """
            UPDATE risk_state SET
                high_water_mark_usdc = ?,
                kill_floor_usdc = ?,
                killswitch_latched = ?,
                killswitch_reason = ?,
                killswitch_ts = ?,
                updated_ts = ?
            WHERE id = 1
            """,
            (
                int(high_water_mark_micro),
                int(kill_floor_micro),
                1 if killswitch_latched else 0,
                killswitch_reason,
                killswitch_ts,
                int(updated_ts),
            ),
        )
        self.conn.commit()
        state = self.get_risk_state()
        assert state is not None
        return state

    def reset_killswitch(self, now_ms: int) -> RiskState:
        state = self.get_risk_state()
        if state is None:
            state = self.insert_risk_state(0, updated_ts=now_ms)
        updated = self.update_risk_state(
            high_water_mark_micro=state.high_water_mark_micro,
            kill_floor_micro=state.kill_floor_micro,
            killswitch_latched=False,
            killswitch_reason=None,
            killswitch_ts=None,
            updated_ts=now_ms,
        )
        self.add_event("killswitch_reset", {"ts_ms": now_ms}, now_ms)
        return updated

    # ------------------------------------------------------------------ windows
    @staticmethod
    def _row_to_window(row: sqlite3.Row) -> Window:
        return Window(
            window_id=row["window_id"],
            asset=row["asset"],
            t_start=int(row["t_start"]),
            t_end=int(row["t_end"]),
            slug=row["slug"],
            up_token_id=row["up_token_id"],
            down_token_id=row["down_token_id"],
            condition_id=row["condition_id"] or "",
            open_strike=Decimal(row["open_strike"]) if row["open_strike"] else None,
            resolution_side=Side(row["resolution_side"]) if row["resolution_side"] else None,
            resolved_ts=int(row["resolved_ts"]) if row["resolved_ts"] is not None else None,
            created_ts=int(row["created_ts"]),
            updated_ts=int(row["updated_ts"]),
        )

    def upsert_window(self, window: Window, now_ms: int) -> Window:
        self.conn.execute(
            """
            INSERT INTO windows(
                window_id, asset, t_start, t_end, slug, up_token_id, down_token_id,
                condition_id, open_strike, created_ts, updated_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(window_id) DO UPDATE SET
                up_token_id = excluded.up_token_id,
                down_token_id = excluded.down_token_id,
                condition_id = CASE WHEN excluded.condition_id != '' THEN excluded.condition_id
                                    ELSE windows.condition_id END,
                open_strike = COALESCE(excluded.open_strike, windows.open_strike),
                updated_ts = excluded.updated_ts
            """,
            (
                window.window_id,
                window.asset,
                int(window.t_start),
                int(window.t_end),
                window.slug,
                window.up_token_id,
                window.down_token_id,
                window.condition_id,
                str(window.open_strike) if window.open_strike is not None else None,
                int(window.created_ts or now_ms),
                int(now_ms),
            ),
        )
        self.conn.commit()
        loaded = self.get_window(window.window_id)
        assert loaded is not None
        return loaded

    def get_window(self, window_id: str) -> Window | None:
        row = self.conn.execute(
            "SELECT * FROM windows WHERE window_id = ?", (window_id,)
        ).fetchone()
        return self._row_to_window(row) if row else None

    def set_window_strike(self, window_id: str, strike: Decimal, now_ms: int) -> None:
        self.conn.execute(
            "UPDATE windows SET open_strike = ?, updated_ts = ? WHERE window_id = ?",
            (str(strike), int(now_ms), window_id),
        )
        self.conn.commit()

    def resolve_window(self, window_id: str, side: Side, now_ms: int) -> None:
        self.conn.execute(
            """
            UPDATE windows SET resolution_side = ?, resolved_ts = ?, updated_ts = ?
            WHERE window_id = ? AND resolution_side IS NULL
            """,
            (side.value, int(now_ms), int(now_ms), window_id),
        )
        self.conn.commit()

    def windows_needing_settlement(self, now_ms: int) -> list[Window]:
        rows = self.conn.execute(
            """
            SELECT DISTINCT w.* FROM windows w
            JOIN positions p ON p.window_id = w.window_id AND p.status = 'ACTIVE'
            WHERE w.resolution_side IS NULL AND w.t_end * 1000 <= ?
            ORDER BY w.t_start ASC
            """,
            (int(now_ms),),
        ).fetchall()
        return [self._row_to_window(row) for row in rows]

    def list_windows(self, limit: int = 100) -> list[Window]:
        rows = self.conn.execute(
            "SELECT * FROM windows ORDER BY t_start DESC LIMIT ?", (int(limit),)
        ).fetchall()
        return [self._row_to_window(row) for row in rows]

    # ------------------------------------------------------------------- orders
    @staticmethod
    def _row_to_order(row: sqlite3.Row) -> OrderRecord:
        raw_shares = Decimal(str(row["shares"]))
        shares: int | Decimal = (
            int(raw_shares)
            if raw_shares == raw_shares.to_integral_value()
            else raw_shares
        )
        return OrderRecord(
            order_id=row["order_id"],
            client_order_id=row["client_order_id"],
            exchange_order_id=row["exchange_order_id"],
            window_id=row["window_id"],
            asset=row["asset"],
            token_id=row["token_id"],
            side=Side(row["side"]),
            limit_price=Decimal(row["limit_price"]),
            shares=shares,
            status=OrderStatus(row["status"]),
            filled_shares=Decimal(row["filled_shares"]),
            filled_cost_micro=int(row["filled_cost_micro"]),
            placed_ts_ms=int(row["placed_ts_ms"]),
            entry_spot_mid=Decimal(row["entry_spot_mid"]) if row["entry_spot_mid"] else None,
            cancel_reason=row["cancel_reason"],
            reject_reason=row["reject_reason"],
            signal_json=row["signal_json"],
            created_ts=int(row["created_ts"]),
            updated_ts=int(row["updated_ts"]),
        )

    def insert_order(
        self,
        *,
        order_id: str,
        client_order_id: str,
        exchange_order_id: str | None,
        window_id: str,
        asset: str,
        token_id: str,
        side: Side,
        limit_price: Decimal,
        shares: int | Decimal,
        status: OrderStatus,
        placed_ts_ms: int,
        entry_spot_mid: Decimal | None,
        signal_json: str,
        now_ms: int,
        reject_reason: str | None = None,
        strategy: str = Strategy.FAIR_VALUE_MAKER.value,
        stage: str = Stage.STAGE_EARLY.value,
        allow_non_five: bool = False,
    ) -> OrderRecord:
        try:
            shares_dec = Decimal(str(shares))
        except Exception as exc:
            raise ValueError("order shares must be a positive number") from exc
        if not shares_dec.is_finite() or shares_dec <= 0:
            raise ValueError("order shares must be a positive number")
        is_window_lock = (
            str(strategy) == "window_lock"
            or strategy_from_signal_json(signal_json) == "window_lock"
        )
        if (
            not allow_non_five
            and shares_dec != 5
            and not is_fvm_tp_signal(signal_json)
            and not (is_window_lock and shares_dec >= 5)
        ):
            raise ValueError("live bot enforces exactly 5 shares per order")
        shares_text = format(shares_dec.normalize(), "f")
        self.conn.execute(
            """
            INSERT INTO orders(
                order_id, client_order_id, exchange_order_id, window_id, asset,
                strategy, stage, token_id, side, limit_price, shares, status,
                filled_shares, filled_cost_micro, placed_ts_ms, entry_spot_mid,
                signal_json, reject_reason, created_ts, updated_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '0', 0,
                      ?, ?, ?, ?, ?, ?)
            """,
            (
                order_id,
                client_order_id,
                exchange_order_id,
                window_id,
                asset,
                str(strategy),
                str(stage),
                token_id,
                side.value,
                str(limit_price),
                shares_text,
                status.value,
                int(placed_ts_ms),
                str(entry_spot_mid) if entry_spot_mid is not None else None,
                signal_json,
                reject_reason,
                int(now_ms),
                int(now_ms),
            ),
        )
        self.conn.commit()
        rec = self.get_order(order_id)
        assert rec is not None
        return rec

    def get_order(self, order_id: str) -> OrderRecord | None:
        row = self.conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        return self._row_to_order(row) if row else None

    def order_strategy(self, order_id: str) -> str | None:
        row = self.conn.execute(
            "SELECT strategy FROM orders WHERE order_id = ?", (order_id,)
        ).fetchone()
        return str(row["strategy"]) if row is not None else None

    def find_order_by_exchange_id(self, exchange_order_id: str) -> OrderRecord | None:
        row = self.conn.execute(
            "SELECT * FROM orders WHERE order_id = ? OR exchange_order_id = ? OR client_order_id = ?",
            (exchange_order_id, exchange_order_id, exchange_order_id),
        ).fetchone()
        return self._row_to_order(row) if row else None

    def set_order_status(
        self,
        order_id: str,
        status: OrderStatus,
        now_ms: int,
        *,
        cancel_reason: str | None = None,
        reject_reason: str | None = None,
        exchange_order_id: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            UPDATE orders SET status = ?, cancel_reason = COALESCE(?, cancel_reason),
                reject_reason = COALESCE(?, reject_reason),
                exchange_order_id = COALESCE(?, exchange_order_id),
                updated_ts = ?
            WHERE order_id = ?
            """,
            (
                status.value,
                cancel_reason,
                reject_reason,
                exchange_order_id,
                int(now_ms),
                order_id,
            ),
        )
        self.conn.commit()

    def update_order_fill(
        self, order_id: str, filled_shares: Decimal, filled_cost_micro: int, now_ms: int
    ) -> None:
        self.conn.execute(
            """
            UPDATE orders SET filled_shares = ?, filled_cost_micro = ?, updated_ts = ?
            WHERE order_id = ?
            """,
            (str(filled_shares), int(filled_cost_micro), int(now_ms), order_id),
        )
        self.conn.commit()

    def list_orders(
        self, *, statuses: tuple[OrderStatus, ...] | None = None, limit: int = 200
    ) -> list[OrderRecord]:
        if statuses:
            placeholders = ",".join("?" for _ in statuses)
            rows = self.conn.execute(
                f"SELECT * FROM orders WHERE status IN ({placeholders}) ORDER BY created_ts DESC LIMIT ?",
                (*[s.value for s in statuses], int(limit)),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM orders ORDER BY created_ts DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [self._row_to_order(row) for row in rows]

    def list_working_orders(self) -> list[OrderRecord]:
        rows = self.conn.execute(
            """
            SELECT * FROM orders
            WHERE status IN ('POSTING', 'OPEN', 'CANCEL_PENDING', 'UNKNOWN')
            ORDER BY created_ts ASC
            """
        ).fetchall()
        return [self._row_to_order(row) for row in rows]

    def orders_for_window(self, window_id: str) -> list[OrderRecord]:
        rows = self.conn.execute(
            "SELECT * FROM orders WHERE window_id = ? ORDER BY created_ts ASC",
            (window_id,),
        ).fetchall()
        return [self._row_to_order(row) for row in rows]

    # -------------------------------------------------------------------- fills
    @staticmethod
    def _row_to_fill(row: sqlite3.Row) -> FillRecord:
        return FillRecord(
            id=int(row["id"]),
            order_id=row["order_id"],
            window_id=row["window_id"],
            asset=row["asset"],
            side=Side(row["side"]),
            token_id=row["token_id"],
            price=Decimal(row["price"]),
            shares=Decimal(row["shares"]),
            notional_micro=int(row["notional_micro"]),
            filled_ts_ms=int(row["filled_ts_ms"]),
            markout_10s_mid=Decimal(row["markout_10s_mid"]) if row["markout_10s_mid"] else None,
            markout_10s_ts_ms=(
                int(row["markout_10s_ts_ms"]) if row["markout_10s_ts_ms"] is not None else None
            ),
            markout_30s_mid=Decimal(row["markout_30s_mid"]) if row["markout_30s_mid"] else None,
            markout_30s_ts_ms=(
                int(row["markout_30s_ts_ms"]) if row["markout_30s_ts_ms"] is not None else None
            ),
        )

    def insert_fill(
        self,
        *,
        order_id: str,
        window_id: str,
        asset: str,
        side: Side,
        token_id: str,
        price: Decimal,
        shares: Decimal,
        notional_micro: int,
        filled_ts_ms: int,
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO fills(
                order_id, window_id, asset, side, token_id, price, shares,
                notional_micro, filled_ts_ms, created_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                order_id,
                window_id,
                asset,
                side.value,
                token_id,
                str(price),
                str(shares),
                int(notional_micro),
                int(filled_ts_ms),
                int(filled_ts_ms),
            ),
        )
        self.conn.commit()
        assert cur.lastrowid is not None
        return int(cur.lastrowid)

    def list_fills(self, limit: int = 500) -> list[FillRecord]:
        rows = self.conn.execute(
            "SELECT * FROM fills ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
        return [self._row_to_fill(row) for row in rows]

    def fills_due_for_markout(self, now_ms: int) -> list[FillRecord]:
        rows = self.conn.execute(
            """
            SELECT * FROM fills
            WHERE (markout_10s_mid IS NULL AND filled_ts_ms + 10000 <= ?)
               OR (markout_30s_mid IS NULL AND filled_ts_ms + 30000 <= ?)
            ORDER BY filled_ts_ms ASC, id ASC
            """,
            (int(now_ms), int(now_ms)),
        ).fetchall()
        return [self._row_to_fill(row) for row in rows]

    def record_markout(self, fill_id: int, horizon_s: int, mid: Decimal, ts_ms: int) -> None:
        if horizon_s == 10:
            self.conn.execute(
                "UPDATE fills SET markout_10s_mid = ?, markout_10s_ts_ms = ? WHERE id = ?",
                (str(mid), int(ts_ms), int(fill_id)),
            )
        elif horizon_s == 30:
            self.conn.execute(
                "UPDATE fills SET markout_30s_mid = ?, markout_30s_ts_ms = ? WHERE id = ?",
                (str(mid), int(ts_ms), int(fill_id)),
            )
        else:
            raise ValueError(f"unsupported markout horizon: {horizon_s}")
        self.conn.commit()

    # ---------------------------------------------------------------- positions
    @staticmethod
    def _row_to_position(row: sqlite3.Row) -> PositionRecord:
        return PositionRecord(
            id=int(row["id"]),
            window_id=row["window_id"],
            asset=row["asset"],
            token_id=row["token_id"],
            side=Side(row["side"]),
            shares=Decimal(row["shares"]),
            cost_micro=int(row["cost_micro"]),
            opened_ts_ms=int(row["opened_ts_ms"]),
            status=row["status"],
            settlement_payout_micro=(
                int(row["settlement_payout_micro"])
                if row["settlement_payout_micro"] is not None
                else None
            ),
            settled_ts_ms=(
                int(row["settled_ts_ms"]) if row["settled_ts_ms"] is not None else None
            ),
        )

    def add_position_fill(
        self,
        *,
        window_id: str,
        asset: str,
        token_id: str,
        side: Side,
        shares: Decimal,
        cost_micro: int,
        ts_ms: int,
    ) -> None:
        existing = self.conn.execute(
            "SELECT id, shares, cost_micro FROM positions WHERE window_id = ? AND token_id = ? AND status = 'ACTIVE'",
            (window_id, token_id),
        ).fetchone()
        if existing is None:
            self.conn.execute(
                """
                INSERT INTO positions(
                    window_id, asset, token_id, side, shares, cost_micro, opened_ts_ms, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'ACTIVE')
                """,
                (
                    window_id,
                    asset,
                    token_id,
                    side.value,
                    str(shares),
                    int(cost_micro),
                    int(ts_ms),
                ),
            )
        else:
            new_shares = Decimal(existing["shares"]) + shares
            new_cost = int(existing["cost_micro"]) + int(cost_micro)
            self.conn.execute(
                "UPDATE positions SET shares = ?, cost_micro = ? WHERE id = ?",
                (str(new_shares), new_cost, int(existing["id"])),
            )
        self.conn.commit()

    def active_positions(self) -> list[PositionRecord]:
        rows = self.conn.execute(
            "SELECT * FROM positions WHERE status = 'ACTIVE' ORDER BY id ASC"
        ).fetchall()
        return [self._row_to_position(row) for row in rows]

    def active_positions_for_window(self, window_id: str) -> list[PositionRecord]:
        rows = self.conn.execute(
            "SELECT * FROM positions WHERE window_id = ? AND status = 'ACTIVE' ORDER BY id ASC",
            (window_id,),
        ).fetchall()
        return [self._row_to_position(row) for row in rows]

    def active_positions_for_asset(self, asset: str) -> list[PositionRecord]:
        rows = self.conn.execute(
            "SELECT * FROM positions WHERE asset = ? AND status = 'ACTIVE' ORDER BY id ASC",
            (asset,),
        ).fetchall()
        return [self._row_to_position(row) for row in rows]

    def active_position_cost_micro(self) -> int:
        row = self.conn.execute(
            "SELECT COALESCE(SUM(cost_micro), 0) AS total FROM positions WHERE status = 'ACTIVE'"
        ).fetchone()
        return int(row["total"])

    def settled_token_ids(self) -> set[str]:
        """Token IDs for positions already settled locally (closed in DB)."""
        rows = self.conn.execute(
            "SELECT DISTINCT token_id FROM positions WHERE status = 'SETTLED'"
        ).fetchall()
        return {str(row["token_id"]) for row in rows}

    def close_positions_for_window(
        self, window_id: str, payouts: dict[int, int], now_ms: int
    ) -> None:
        for position_id, payout in payouts.items():
            self.conn.execute(
                """
                UPDATE positions SET status = 'SETTLED', settlement_payout_micro = ?,
                    settled_ts_ms = ? WHERE id = ? AND status = 'ACTIVE'
                """,
                (int(payout), int(now_ms), int(position_id)),
            )
        self.conn.commit()

    # --------------------------------------------------------------- settlements
    @staticmethod
    def _row_to_settlement(row: sqlite3.Row) -> SettlementRecord:
        return SettlementRecord(
            id=int(row["id"]),
            window_id=row["window_id"],
            asset=row["asset"],
            winning_side=Side(row["winning_side"]),
            payout_micro=int(row["payout_micro"]),
            cost_micro=int(row["cost_micro"]),
            realized_pnl_micro=int(row["realized_pnl_micro"]),
            settled_ts_ms=int(row["settled_ts_ms"]),
            condition_id=row["condition_id"] or "",
            redeemed_ts_ms=(
                int(row["redeemed_ts_ms"]) if row["redeemed_ts_ms"] is not None else None
            ),
            redeem_tx_hash=row["redeem_tx_hash"],
            redeem_attempts=int(row["redeem_attempts"]),
            last_redeem_error=row["last_redeem_error"],
        )

    def insert_settlement(
        self,
        *,
        window_id: str,
        asset: str,
        winning_side: Side,
        payout_micro: int,
        cost_micro: int,
        settled_ts_ms: int,
        condition_id: str,
    ) -> SettlementRecord:
        pnl = int(payout_micro) - int(cost_micro)
        self.conn.execute(
            """
            INSERT INTO settlements(
                window_id, asset, winning_side, payout_micro, cost_micro,
                realized_pnl_micro, settled_ts_ms, condition_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(window_id) DO NOTHING
            """,
            (
                window_id,
                asset,
                winning_side.value,
                int(payout_micro),
                int(cost_micro),
                int(pnl),
                int(settled_ts_ms),
                condition_id or "",
            ),
        )
        self.conn.commit()
        rec = self.get_settlement_by_window(window_id)
        assert rec is not None
        return rec

    def record_tp_exit_settlement(
        self,
        *,
        position_id: int,
        window_id: str,
        asset: str,
        winning_side: Side,
        payout_micro: int,
        cost_micro: int,
        settled_ts_ms: int,
        condition_id: str,
    ) -> SettlementRecord:
        """Close a TP-sold position and immediately mark its settlement redeemed."""
        self.conn.execute(
            """
            UPDATE positions SET status = 'SETTLED', settlement_payout_micro = ?,
                settled_ts_ms = ?
            WHERE id = ? AND status = 'ACTIVE'
            """,
            (int(payout_micro), int(settled_ts_ms), int(position_id)),
        )
        pnl = int(payout_micro) - int(cost_micro)
        self.conn.execute(
            """
            INSERT INTO settlements(
                window_id, asset, winning_side, payout_micro, cost_micro,
                realized_pnl_micro, settled_ts_ms, condition_id,
                redeemed_ts_ms, redeem_tx_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(window_id) DO NOTHING
            """,
            (
                window_id,
                asset,
                winning_side.value,
                int(payout_micro),
                int(cost_micro),
                int(pnl),
                int(settled_ts_ms),
                condition_id or "",
                int(settled_ts_ms),
                "fvm_tp_sell",
            ),
        )
        self.conn.commit()
        rec = self.get_settlement_by_window(window_id)
        assert rec is not None
        return rec

    def get_settlement_by_window(self, window_id: str) -> SettlementRecord | None:
        row = self.conn.execute(
            "SELECT * FROM settlements WHERE window_id = ?", (window_id,)
        ).fetchone()
        return self._row_to_settlement(row) if row else None

    def list_settlements(self, limit: int = 200) -> list[SettlementRecord]:
        rows = self.conn.execute(
            "SELECT * FROM settlements ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
        return [self._row_to_settlement(row) for row in rows]

    def unredeemed_winning_payouts_micro(self) -> int:
        row = self.conn.execute(
            """
            SELECT COALESCE(SUM(payout_micro), 0) AS total FROM settlements
            WHERE payout_micro > 0 AND redeemed_ts_ms IS NULL
            """
        ).fetchone()
        return int(row["total"])

    def pending_redemptions(self) -> list[SettlementRecord]:
        rows = self.conn.execute(
            """
            SELECT * FROM settlements
            WHERE payout_micro > 0 AND redeemed_ts_ms IS NULL
            ORDER BY settled_ts_ms ASC, id ASC
            """
        ).fetchall()
        return [self._row_to_settlement(row) for row in rows]

    def mark_redeemed(self, settlement_id: int, tx_hash: str, now_ms: int) -> None:
        self.conn.execute(
            """
            UPDATE settlements SET redeemed_ts_ms = ?, redeem_tx_hash = ?,
                redeem_attempts = redeem_attempts + 1, last_redeem_error = NULL
            WHERE id = ?
            """,
            (int(now_ms), tx_hash, int(settlement_id)),
        )
        self.conn.commit()

    def mark_redeem_failed(self, settlement_id: int, error: str) -> None:
        self.conn.execute(
            """
            UPDATE settlements SET redeem_attempts = redeem_attempts + 1,
                last_redeem_error = ? WHERE id = ?
            """,
            (str(error)[:500], int(settlement_id)),
        )
        self.conn.commit()

    # ------------------------------------------------------- exposure/risk views
    def working_assets(self) -> set[str]:
        rows = self.conn.execute(
            "SELECT DISTINCT asset FROM orders WHERE status IN ('POSTING', 'OPEN', 'CANCEL_PENDING')"
        ).fetchall()
        return {row["asset"] for row in rows}

    def active_position_assets(self) -> set[str]:
        rows = self.conn.execute(
            "SELECT DISTINCT asset FROM positions WHERE status = 'ACTIVE'"
        ).fetchall()
        return {row["asset"] for row in rows}

    def asset_has_exposure(self, asset: str) -> bool:
        if asset in self.working_assets() or asset in self.active_position_assets():
            return True
        row = self.conn.execute(
            "SELECT 1 FROM orders WHERE asset = ? AND status = 'UNKNOWN' LIMIT 1", (asset,)
        ).fetchone()
        return row is not None

    def exposure_slots(self) -> set[str]:
        """Assets occupying one of the 3 global slots (active position or working order)."""
        return self.working_assets() | self.active_position_assets()

    def window_has_trade(self, asset: str, window_id: str) -> bool:
        """True when the asset/window already has a working/filled order or position."""
        order_row = self.conn.execute(
            """
            SELECT 1 FROM orders
            WHERE asset = ? AND window_id = ?
              AND status IN ('POSTING', 'OPEN', 'CANCEL_PENDING', 'UNKNOWN', 'FILLED')
            LIMIT 1
            """,
            (str(asset), str(window_id)),
        ).fetchone()
        if order_row is not None:
            return True
        pos_row = self.conn.execute(
            """
            SELECT 1 FROM positions
            WHERE asset = ? AND window_id = ? AND status IN ('ACTIVE', 'SETTLED')
            LIMIT 1
            """,
            (str(asset), str(window_id)),
        ).fetchone()
        return pos_row is not None

    def count_open_window_lock(self) -> int:
        """Count distinct windows with an open order or active position in window_lock."""
        window_ids: set[str] = set()
        working_rows = self.conn.execute(
            """
            SELECT window_id, signal_json FROM orders
            WHERE status IN ('POSTING', 'OPEN', 'CANCEL_PENDING', 'UNKNOWN')
            """
        ).fetchall()
        for row in working_rows:
            if strategy_from_signal_json(row["signal_json"]) == Strategy.WINDOW_LOCK.value:
                window_ids.add(str(row["window_id"]))
        active_rows = self.conn.execute(
            "SELECT DISTINCT window_id FROM positions WHERE status = 'ACTIVE'"
        ).fetchall()
        for row in active_rows:
            wid = str(row["window_id"])
            if wid in window_ids:
                continue
            order_rows = self.conn.execute(
                "SELECT signal_json FROM orders WHERE window_id = ?", (wid,)
            ).fetchall()
            if any(
                strategy_from_signal_json(order["signal_json"]) == Strategy.WINDOW_LOCK.value
                for order in order_rows
            ):
                window_ids.add(wid)
        return len(window_ids)

    def summary_counts(self) -> dict[str, int]:
        def count(sql: str) -> int:
            row = self.conn.execute(sql).fetchone()
            return int(row[0]) if row else 0

        return {
            "windows": count("SELECT COUNT(*) FROM windows"),
            "orders": count("SELECT COUNT(*) FROM orders"),
            "open_orders": count(
                "SELECT COUNT(*) FROM orders WHERE status IN ('POSTING','OPEN','CANCEL_PENDING')"
            ),
            "fills": count("SELECT COUNT(*) FROM fills"),
            "active_positions": count("SELECT COUNT(*) FROM positions WHERE status='ACTIVE'"),
            "settlements": count("SELECT COUNT(*) FROM settlements"),
            "pending_redemptions": count(
                "SELECT COUNT(*) FROM settlements WHERE payout_micro > 0 AND redeemed_ts_ms IS NULL"
            ),
        }


# Re-exported helper for tests/config convenience.
def micro_from_usd(value: str | Decimal) -> int:
    return usd_to_micro(value)


__all__ = [
    "KILL_DISTANCE_MICRO",
    "ZERO",
    "Database",
    "is_fvm_tp_signal",
    "micro_from_usd",
    "strategy_from_signal_json",
]
