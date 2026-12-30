"""Polymarket CLOB public market WebSocket feed parsing and async client."""

from __future__ import annotations

import asyncio
import json
import logging
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from turbo_edge_live.config import DEFAULT_CLOB_WS_URL

PING_INTERVAL_SEC = 10.0
SILENCE_TIMEOUT_SEC = 15.0
log = logging.getLogger(__name__)


def _ssl_context() -> ssl.SSLContext:  # pragma: no cover - environment SSL plumbing
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


@dataclass(frozen=True, slots=True)
class PmEvent:
    kind: str
    token_id: str | None = None
    book_side: str | None = None
    price: Decimal | None = None
    size: int = 0
    bids: tuple[tuple[Decimal, int], ...] = ()
    asks: tuple[tuple[Decimal, int], ...] = ()
    tick_size: Decimal | None = None


def build_subscription(token_ids: list[str], *, initial_dump: bool = True) -> str:
    return json.dumps(
        {"assets_ids": list(token_ids), "type": "market", "initial_dump": initial_dump}
    )


def parse_levels(value: Any) -> tuple[tuple[Decimal, int], ...]:
    if not isinstance(value, list):
        return ()
    levels: list[tuple[Decimal, int]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        try:
            price = Decimal(str(item["price"]))
            size_dec = Decimal(str(item.get("size", "0")))
        except (KeyError, InvalidOperation, ValueError, TypeError):
            continue
        if price <= 0 or size_dec < 0:
            continue
        if size_dec > 0:
            size = max(1, int(size_dec))
            levels.append((price, size))
    return tuple(levels)


def _parse_one(event: dict[str, Any]) -> list[PmEvent]:
    event_type = event.get("event_type") or event.get("type")
    if event_type == "book":
        token_id = event.get("asset_id") or event.get("token_id")
        if not isinstance(token_id, str) or not token_id:
            return []
        return [
            PmEvent(
                kind="book",
                token_id=token_id,
                bids=parse_levels(event.get("bids") or event.get("b")),
                asks=parse_levels(event.get("asks") or event.get("a")),
            )
        ]
    if event_type == "price_change":
        top_token = event.get("asset_id") or event.get("token_id")
        changes = event.get("price_changes")
        if changes is None:
            changes = event.get("changes")
        if not isinstance(changes, list):
            return []
        parsed: list[PmEvent] = []
        for change in changes:
            if not isinstance(change, dict):
                continue
            token_id = change.get("asset_id") or change.get("token_id") or top_token
            if not isinstance(token_id, str) or not token_id:
                continue
            try:
                price = Decimal(str(change["price"]))
                size_dec = Decimal(str(change["size"]))
            except (KeyError, InvalidOperation, ValueError, TypeError):
                continue
            if price <= 0 or size_dec < 0:
                continue
            raw_side = str(change.get("side") or "").upper()
            book_side = "bid" if raw_side == "BUY" else "ask" if raw_side == "SELL" else None
            if book_side is None:
                continue
            parsed.append(
                PmEvent(
                    kind="price_change",
                    token_id=token_id,
                    book_side=book_side,
                    price=price,
                    size=max(1, int(size_dec)) if size_dec > 0 else 0,
                )
            )
        return parsed
    if event_type == "last_trade_price":
        token_id = event.get("asset_id") or event.get("token_id")
        if not isinstance(token_id, str) or not token_id:
            return []
        try:
            price = Decimal(str(event["price"]))
            size = int(Decimal(str(event.get("size", "0"))))
        except (KeyError, InvalidOperation, ValueError, TypeError):
            return []
        if price <= 0:
            return []
        side = str(event.get("side")) if event.get("side") is not None else None
        return [
            PmEvent(
                kind="last_trade_price",
                token_id=token_id,
                book_side=side,
                price=price,
                size=max(0, size),
            )
        ]
    if event_type == "tick_size_change":
        token_id = event.get("asset_id") or event.get("token_id")
        if not isinstance(token_id, str) or not token_id:
            return []
        try:
            tick_size = Decimal(str(event.get("new_tick_size") or event.get("tick_size")))
        except (InvalidOperation, ValueError, TypeError):
            return []
        if tick_size <= 0:
            return []
        return [PmEvent(kind="tick_size_change", token_id=token_id, tick_size=tick_size)]
    return []


def parse_polymarket_message(raw: str | bytes, recv_ts_ms: int | None = None) -> list[PmEvent]:
    _ = recv_ts_ms
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return []
    else:
        text = raw
    stripped = text.strip()
    if not stripped:
        return []
    if stripped.upper() == "PONG":
        return [PmEvent(kind="pong")]
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return []
    items = payload if isinstance(payload, list) else [payload]
    events: list[PmEvent] = []
    for item in items:
        if isinstance(item, dict):
            events.extend(_parse_one(item))
    return events


def is_feed_silent(
    last_data_monotonic: float, now_monotonic: float, threshold: float = SILENCE_TIMEOUT_SEC
) -> bool:
    return (now_monotonic - last_data_monotonic) > threshold


class PolymarketFeed:
    """Public CLOB market WebSocket keyed directly by token IDs."""

    def __init__(
        self,
        token_provider: Callable[[], list[str]],
        *,
        on_book: Callable[[str, list[tuple[Decimal, int]], list[tuple[Decimal, int]], int], None],
        on_price_change: Callable[[str, str, Decimal, int, int], None],
        on_tick_size_change: Callable[[str, Decimal, int], None] | None = None,
        on_connect: Callable[[int], None] | None = None,
        on_disconnect: Callable[[int], None] | None = None,
        ws_url: str = DEFAULT_CLOB_WS_URL,
    ) -> None:
        self.token_provider = token_provider
        self.on_book = on_book
        self.on_price_change = on_price_change
        self.on_tick_size_change = on_tick_size_change
        self.on_connect = on_connect
        self.on_disconnect = on_disconnect
        self.ws_url = ws_url
        self.rest_url = "https://clob.polymarket.com"

    async def _seed_books(
        self, client: Any, ts_ms: int, token_ids: list[str] | None = None
    ) -> None:  # pragma: no cover - network boundary
        token_ids = list(token_ids) if token_ids is not None else self.token_provider()
        if not token_ids:
            return
        for token_id in token_ids:
            try:
                response = await client.get(
                    f"{self.rest_url}/book", params={"token_id": token_id}
                )
                if response.status_code != 200:
                    continue
                payload = response.json()
                if isinstance(payload, dict):
                    payload = {"event_type": "book", "asset_id": token_id, **payload}
                    for event in parse_polymarket_message(json.dumps(payload)):
                        if event.kind == "book":
                            self.on_book(
                                token_id, list(event.bids), list(event.asks), ts_ms
                            )
            except Exception:
                continue

    async def run(self) -> None:  # pragma: no cover - network loop
        import httpx
        import websockets

        backoff = 1.0
        while True:
            token_ids = self.token_provider()
            if not token_ids:
                await asyncio.sleep(1.0)
                continue
            ping_task: asyncio.Task[None] | None = None
            sub_task: asyncio.Task[None] | None = None
            watchdog_task: asyncio.Task[None] | None = None
            try:
                async with websockets.connect(
                    self.ws_url,
                    open_timeout=10,
                    close_timeout=5,
                    ssl=_ssl_context(),
                ) as ws:
                    await ws.send(build_subscription(token_ids))
                    backoff = 1.0
                    connected_ms = int(time.time() * 1000)
                    if self.on_connect is not None:
                        self.on_connect(connected_ms)
                    async with httpx.AsyncClient(timeout=10.0) as http:
                        await self._seed_books(http, connected_ms, token_ids)
                    subscribed_ids = set(token_ids)

                    async def _ping() -> None:
                        while True:
                            await asyncio.sleep(PING_INTERVAL_SEC)
                            await ws.send("PING")

                    async def _subscription_updates() -> None:
                        nonlocal subscribed_ids
                        while True:
                            await asyncio.sleep(1.0)
                            current = set(self.token_provider())
                            if current and current != subscribed_ids:
                                added = sorted(current - subscribed_ids)
                                await ws.send(build_subscription(sorted(current)))
                                subscribed_ids = current
                                if added:
                                    async with httpx.AsyncClient(timeout=10.0) as http:
                                        await self._seed_books(http, int(time.time() * 1000), added)

                    last_data = [time.monotonic()]
                    last_data_at = last_data

                    async def _watchdog(data_at: list[float]) -> None:
                        while True:
                            await asyncio.sleep(1.0)
                            if is_feed_silent(data_at[0], time.monotonic()):
                                await ws.close()
                                return

                    ping_task = asyncio.create_task(_ping())
                    sub_task = asyncio.create_task(_subscription_updates())
                    watchdog_task = asyncio.create_task(_watchdog(last_data_at))
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), timeout=SILENCE_TIMEOUT_SEC)
                        now_ms = int(time.time() * 1000)
                        events = parse_polymarket_message(raw, now_ms)
                        if not events or events[0].kind == "pong":
                            continue
                        got_data = False
                        for event in events:
                            if event.token_id is None:
                                continue
                            if event.kind == "book":
                                self.on_book(
                                    event.token_id, list(event.bids), list(event.asks), now_ms
                                )
                                got_data = True
                            elif (
                                event.kind == "price_change"
                                and event.book_side
                                and event.price is not None
                            ):
                                self.on_price_change(
                                    event.token_id,
                                    event.book_side,
                                    event.price,
                                    event.size,
                                    now_ms,
                                )
                                got_data = True
                            elif event.kind == "tick_size_change" and event.tick_size is not None:
                                if self.on_tick_size_change is not None:
                                    self.on_tick_size_change(
                                        event.token_id, event.tick_size, now_ms
                                    )
                                got_data = True
                        if got_data:
                            last_data[0] = time.monotonic()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("polymarket ws disconnected (%s); retrying in %.1fs", exc, backoff)
                if self.on_disconnect is not None:
                    self.on_disconnect(int(time.time() * 1000))
                await asyncio.sleep(backoff)
                backoff = min(15.0, backoff * 2.0)
            finally:
                for task in (ping_task, sub_task, watchdog_task):
                    if task is not None:
                        task.cancel()
