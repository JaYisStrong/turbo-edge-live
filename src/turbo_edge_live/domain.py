"""Domain enums, dataclasses, and state constants for the live bot."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from typing import Any


class Side(StrEnum):
    UP = "Up"
    DOWN = "Down"

    @property
    def direction(self) -> int:
        return 1 if self is Side.UP else -1

    @property
    def opposite(self) -> Side:
        return Side.DOWN if self is Side.UP else Side.UP


class Strategy(StrEnum):
    FAIR_VALUE_MAKER = "fair_value_maker"
    WINDOW_LOCK = "window_lock"


class Stage(StrEnum):
    STAGE_EARLY = "stage_early"
    STAGE_LOCK = "stage_lock"


ALLOWED_ASSETS: tuple[str, ...] = ("BTC", "DOGE", "XRP", "SOL")
BLACKOUT_ASSETS: tuple[str, ...] = ("ETH",)


class OrderStatus(StrEnum):
    POSTING = "POSTING"
    OPEN = "OPEN"
    CANCEL_PENDING = "CANCEL_PENDING"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"
    UNKNOWN = "UNKNOWN"


WORKING_STATUSES: frozenset[OrderStatus] = frozenset(
    {OrderStatus.POSTING, OrderStatus.OPEN, OrderStatus.CANCEL_PENDING, OrderStatus.UNKNOWN}
)
ACTIVE_EXPOSURE_STATUSES: frozenset[OrderStatus] = frozenset(
    {OrderStatus.POSTING, OrderStatus.OPEN, OrderStatus.CANCEL_PENDING}
)


@dataclass(slots=True)
class Window:
    window_id: str
    asset: str
    t_start: int
    t_end: int
    slug: str
    up_token_id: str
    down_token_id: str
    condition_id: str = ""
    open_strike: Decimal | None = None
    resolution_side: Side | None = None
    resolved_ts: int | None = None
    created_ts: int = 0
    updated_ts: int = 0

    @property
    def t_start_ms(self) -> int:
        return self.t_start * 1000

    @property
    def t_end_ms(self) -> int:
        return self.t_end * 1000

    def token_for(self, side: Side) -> str:
        return self.up_token_id if side is Side.UP else self.down_token_id

    def side_for_token(self, token_id: str) -> Side | None:
        if token_id == self.up_token_id:
            return Side.UP
        if token_id == self.down_token_id:
            return Side.DOWN
        return None


@dataclass(frozen=True, slots=True)
class OrderPlan:
    strategy: Strategy
    stage: Stage
    side: Side
    limit_price: Decimal
    shares: int
    snapshot: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EquitySnapshot:
    spendable_pusd_micro: int
    open_order_collateral_micro: int
    active_position_cost_micro: int
    unredeemed_winning_payouts_micro: int

    @property
    def total_equity_micro(self) -> int:
        return (
            self.spendable_pusd_micro
            + self.open_order_collateral_micro
            + self.active_position_cost_micro
            + self.unredeemed_winning_payouts_micro
        )


@dataclass(frozen=True, slots=True)
class RiskDecision:
    high_water_mark_micro: int
    kill_floor_micro: int
    total_equity_micro: int
    killswitch_latched: bool
    kill_triggered: bool
    cancel_all: bool
    reason: str | None
    updated_ts: int


@dataclass(frozen=True, slots=True)
class RiskState:
    high_water_mark_micro: int
    kill_floor_micro: int
    killswitch_latched: bool
    killswitch_reason: str | None
    killswitch_ts: int | None
    updated_ts: int


@dataclass(frozen=True, slots=True)
class OrderRecord:
    order_id: str
    client_order_id: str
    exchange_order_id: str | None
    window_id: str
    asset: str
    token_id: str
    side: Side
    limit_price: Decimal
    shares: int | Decimal
    status: OrderStatus
    filled_shares: Decimal
    filled_cost_micro: int
    placed_ts_ms: int
    entry_spot_mid: Decimal | None
    cancel_reason: str | None
    reject_reason: str | None
    signal_json: str
    created_ts: int
    updated_ts: int


@dataclass(frozen=True, slots=True)
class PositionRecord:
    id: int
    window_id: str
    asset: str
    token_id: str
    side: Side
    shares: Decimal
    cost_micro: int
    opened_ts_ms: int
    status: str
    settlement_payout_micro: int | None
    settled_ts_ms: int | None


@dataclass(frozen=True, slots=True)
class SettlementRecord:
    id: int
    window_id: str
    asset: str
    winning_side: Side
    payout_micro: int
    cost_micro: int
    realized_pnl_micro: int
    settled_ts_ms: int
    condition_id: str
    redeemed_ts_ms: int | None
    redeem_tx_hash: str | None
    redeem_attempts: int
    last_redeem_error: str | None


@dataclass(frozen=True, slots=True)
class FillRecord:
    id: int
    order_id: str
    window_id: str
    asset: str
    side: Side
    token_id: str
    price: Decimal
    shares: Decimal
    notional_micro: int
    filled_ts_ms: int
    markout_10s_mid: Decimal | None
    markout_10s_ts_ms: int | None
    markout_30s_mid: Decimal | None
    markout_30s_ts_ms: int | None
