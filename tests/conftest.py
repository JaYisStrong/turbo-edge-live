from __future__ import annotations

import itertools
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from turbo_edge_live.config import Settings
from turbo_edge_live.db import Database
from turbo_edge_live.domain import Side, Window
from turbo_edge_live.gateway import (
    BalanceView,
    CancelResult,
    OpenOrderView,
    OrderAttempt,
    Preflight,
)

TEST_PRIVATE_KEY = "0x" + "11" * 32
# Public address corresponding to TEST_PRIVATE_KEY is computed dynamically in keys tests.
VALID_32 = "0x" + "00" * 32
T0 = 1_800_000_000 - (1_800_000_000 % 900)
_FAKE_SELL_SEQ = itertools.count(1)


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    data: dict[str, Any] = dict(
        private_key=TEST_PRIVATE_KEY,
        clob_api_key="test-key",
        clob_api_secret="test-secret",
        clob_passphrase="test-pass",
        polygon_rpc_url="https://rpc.example.invalid",
        db_path=tmp_path / "live.db",
        min_liquid_usdc_micro=35_000_000,
        kill_distance_usdc_micro=10_000_000,
    )
    data.update(overrides)
    return Settings(**data)


def make_window(
    asset: str = "DOGE",
    t_start: int = T0,
    *,
    up_token: str | None = None,
    down_token: str | None = None,
    condition_id: str = "0x" + "ab" * 32,
) -> Window:
    return Window(
        window_id=f"{asset.lower()}-updown-15m-{t_start}",
        asset=asset,
        t_start=t_start,
        t_end=t_start + 900,
        slug=f"{asset.lower()}-updown-15m-{t_start}",
        up_token_id=up_token or f"{asset}-UP-TOKEN",
        down_token_id=down_token or f"{asset}-DOWN-TOKEN",
        condition_id=condition_id,
        created_ts=t_start * 1000,
        updated_ts=t_start * 1000,
    )


def make_preflight(token_id: str = "DOGE-UP-TOKEN", *, tick: str = "0.01") -> Preflight:
    return Preflight(
        token_id=token_id,
        tick_size=Decimal(tick),
        fee_rate_bps=1000,
        fee_enabled=True,
        neg_risk=False,
        exchange_address="0xE111180000d2663C0091e4f400237545B87B996B",
    )


def make_open_order(
    order_id: str = "ord-1",
    token_id: str = "DOGE-UP-TOKEN",
    *,
    side: str = "BUY",
    price: str = "0.55",
    original: str = "5",
    matched: str = "0",
    status: str = "LIVE",
) -> OpenOrderView:
    return OpenOrderView(
        order_id=order_id,
        token_id=token_id,
        side=side,
        price=Decimal(price),
        original_size=Decimal(original),
        size_matched=Decimal(matched),
        status=status,
        order_type="GTC",
    )


def make_attempt(
    status: str = "accepted",
    order_id: str | None = "ord-1",
    *,
    client_order_id: str = "0xclient",
    candidates: tuple[str, ...] | None = None,
    reason: str | None = None,
    code: str | None = None,
) -> OrderAttempt:
    return OrderAttempt(
        status=status,
        order_id=order_id,
        client_order_id=client_order_id,
        candidate_order_ids=candidates or (client_order_id,),
        reason=reason,
        code=code,
    )


class FakeHeartbeat:
    def __init__(self, healthy: bool = True) -> None:
        self.healthy = healthy
        self.heartbeat_id = "hb"
        self.started = 0
        self.stopped = 0

    def is_healthy(self, now_ms: int | None = None) -> bool:
        return self.healthy

    async def start(self, require_initial: bool = True) -> None:
        self.started += 1

    async def stop(self) -> None:
        self.stopped += 1


class FakeGateway:
    def __init__(self) -> None:
        self.balance = BalanceView(
            balance_micro=100_000_000,
            allowances={"0xE111180000d2663C0091e4f400237545B87B996B": 10**30},
        )
        self.open_orders: list[OpenOrderView] = []
        self.positions: list[Any] = []
        self.order_states: dict[str, OpenOrderView | None] = {}
        self.books: dict[str, Any] = {}
        self.preflights: dict[str, Preflight] = {}
        self.attempts: list[OrderAttempt] = []
        self.cancel_orders_result = CancelResult(canceled=(), not_canceled={})
        self.cancel_all_result = CancelResult(canceled=(), not_canceled={})
        self.cancel_calls: list[Any] = []
        self.cancel_all_calls = 0
        self.place_calls: list[dict[str, Any]] = []
        self.sell_calls: list[dict[str, Any]] = []
        self.sell_attempts: list[OrderAttempt | Exception] = []
        self.get_order_calls: list[str] = []
        self.list_open_calls = 0
        self.balance_calls = 0
        self.position_calls = 0
        self.get_order_error: Exception | None = None
        self.cancel_all_error: Exception | None = None

    async def preflight(self, token_id: str) -> Preflight:
        if token_id in self.preflights:
            return self.preflights[token_id]
        return make_preflight(token_id)

    async def place_post_only_buy(self, **kwargs: Any) -> OrderAttempt:
        self.place_calls.append(kwargs)
        if self.attempts:
            return self.attempts.pop(0)
        return make_attempt()

    async def place_post_only_sell(self, **kwargs: Any) -> OrderAttempt:
        self.sell_calls.append(kwargs)
        if self.sell_attempts:
            item = self.sell_attempts.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        seq = next(_FAKE_SELL_SEQ)
        order_id = f"sell-{seq}"
        client_order_id = f"client-sell-{seq}"
        token_id = str(kwargs.get("token_id") or "DOGE-UP-TOKEN")
        price = str(kwargs.get("price") or "0.85")
        shares = kwargs.get("shares", 5)
        self.order_states.setdefault(
            order_id,
            make_open_order(
                order_id,
                token_id=token_id,
                side="SELL",
                price=price,
                original=str(shares),
                matched="0",
                status="LIVE",
            ),
        )
        return make_attempt(order_id=order_id, client_order_id=client_order_id)

    async def get_balance_allowance(self) -> BalanceView:
        self.balance_calls += 1
        return self.balance

    async def list_open_orders(self) -> list[OpenOrderView]:
        self.list_open_calls += 1
        return list(self.open_orders)

    async def get_positions(self) -> list[Any]:
        self.position_calls += 1
        return list(self.positions)

    async def get_order(self, order_id: str) -> OpenOrderView | None:
        self.get_order_calls.append(order_id)
        if self.get_order_error is not None:
            raise self.get_order_error
        return self.order_states.get(order_id)

    async def cancel_orders(self, ids: list[str]) -> CancelResult:
        self.cancel_calls.append(list(ids))
        if self.cancel_orders_result.canceled or self.cancel_orders_result.not_canceled:
            return self.cancel_orders_result
        return CancelResult(canceled=tuple(ids), not_canceled={})

    async def cancel_all(self) -> CancelResult:
        self.cancel_all_calls += 1
        if self.cancel_all_error is not None:
            raise self.cancel_all_error
        return self.cancel_all_result

    async def get_order_book(self, token_id: str) -> Any:
        from turbo_edge_live.gateway import BookSnapshot

        return self.books.get(token_id, BookSnapshot(token_id=token_id, bids=(), asks=()))


class FakeGamma:
    def __init__(self) -> None:
        self.events: dict[tuple[str, int], dict[str, Any] | Exception] = {}
        self.outcomes: dict[tuple[str, int], Side | Exception | None] = {}
        self.discover_calls: list[tuple[str, int, int]] = []
        self.fetch_calls: list[tuple[str, int]] = []

    async def discover(self, asset: str, t_start: int, now_ms: int) -> Window:
        self.discover_calls.append((asset, t_start, now_ms))
        value = self.events.get((asset, t_start))
        if isinstance(value, Exception):
            raise value
        if value is None:
            raise AssertionError(f"no fake gamma event for {asset} {t_start}")
        from turbo_edge_live.discovery import window_from_gamma

        return window_from_gamma(value, asset, t_start, now_ms)

    async def fetch_outcome(self, asset: str, t_start: int) -> Side | None:
        self.fetch_calls.append((asset, t_start))
        value = self.outcomes.get((asset, t_start))
        if isinstance(value, Exception):
            raise value
        return value


def gamma_event_dict(asset: str, t_start: int) -> dict[str, Any]:
    slug = f"{asset.lower()}-updown-15m-{t_start}"
    return {
        "slug": slug,
        "title": slug,
        "markets": [
            {
                "conditionId": "0x" + "cd" * 32,
                "clobTokenIds": f'["{asset}-UP-TOKEN", "{asset}-DOWN-TOKEN"]',
                "outcomes": '["Up", "Down"]',
            }
        ],
    }


@pytest.fixture
def db(tmp_path: Path) -> Database:
    database = Database(tmp_path / "test.db")
    yield database
    database.close()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)
