"""In-memory price-level order book for one outcome token."""

from __future__ import annotations

from decimal import Decimal

from turbo_edge_live.domain import Side


class OrderBook:
    """Mutable bids/asks keyed by Decimal price with integer share sizes."""

    __slots__ = ("asks", "bids")

    def __init__(self) -> None:
        self.bids: dict[Decimal, int] = {}
        self.asks: dict[Decimal, int] = {}

    def clear(self) -> None:
        self.bids.clear()
        self.asks.clear()

    def set_snapshot(
        self,
        bids: dict[Decimal, int] | list[tuple[Decimal, int]],
        asks: dict[Decimal, int] | list[tuple[Decimal, int]],
    ) -> None:
        self.bids = self._normalize(bids)
        self.asks = self._normalize(asks)

    @staticmethod
    def _normalize(
        levels: dict[Decimal, int] | list[tuple[Decimal, int]],
    ) -> dict[Decimal, int]:
        items = levels.items() if isinstance(levels, dict) else levels
        result: dict[Decimal, int] = {}
        for price, size in items:
            dec_price = Decimal(price)
            dec_size = Decimal(size)
            if dec_size > 0 and dec_price > 0:
                result[dec_price] = int(dec_size)
        return result

    def set_level(self, book_side: str, price: Decimal, size: int) -> None:
        levels = self.bids if book_side == "bid" else self.asks
        if size <= 0:
            levels.pop(price, None)
        else:
            levels[price] = int(size)

    def best_bid(self) -> Decimal | None:
        return max(self.bids) if self.bids else None

    def best_ask(self) -> Decimal | None:
        return min(self.asks) if self.asks else None

    def spread(self) -> Decimal | None:
        bid, ask = self.best_bid(), self.best_ask()
        if bid is None or ask is None:
            return None
        return ask - bid

    def mid(self) -> Decimal | None:
        bid, ask = self.best_bid(), self.best_ask()
        if bid is None or ask is None:
            return None
        return (bid + ask) / 2

    def is_two_sided(self) -> bool:
        return self.best_bid() is not None and self.best_ask() is not None


def favored_side(up_book: OrderBook, down_book: OrderBook) -> tuple[Side, Decimal] | None:
    """Favored side has the strictly higher best ask; ties are no signal."""
    up_ask, down_ask = up_book.best_ask(), down_book.best_ask()
    if up_ask is None or down_ask is None or up_ask == down_ask:
        return None
    if up_ask > down_ask:
        return Side.UP, up_ask
    return Side.DOWN, down_ask
