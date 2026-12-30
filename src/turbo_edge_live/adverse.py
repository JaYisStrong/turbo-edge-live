"""Adverse-selection and quote-TTL guards for resting maker bids."""

from __future__ import annotations

from decimal import Decimal

from turbo_edge_live.domain import Side
from turbo_edge_live.money import as_decimal

ADVERSE_MOVE_THRESHOLD = Decimal("0.0005")  # 2.5 bps
MAX_QUOTE_TTL_MS = 12_000


def adverse_move_fraction(side: Side, entry_spot_mid: Decimal, current_spot_mid: Decimal) -> Decimal:
    """Signed spot move relative to quote time, positive when moving against the bid side.

    Up-outcome bids are hurt when spot falls; Down-outcome bids are hurt when spot rises.
    Returns negative values for favorable moves.
    """
    entry = as_decimal(entry_spot_mid)
    current = as_decimal(current_spot_mid)
    if entry <= 0 or current <= 0:
        raise ValueError("spot mid must be positive")
    return Decimal(side.direction) * (current - entry) / entry * Decimal(-1)


def is_adverse_move(
    side: Side,
    entry_spot_mid: Decimal | None,
    current_spot_mid: Decimal | None,
    threshold: Decimal = ADVERSE_MOVE_THRESHOLD,
) -> bool:
    """True when Binance spot mid has moved against the bid side by >= threshold (2.5 bps)."""
    if entry_spot_mid is None or current_spot_mid is None:
        return False
    try:
        adverse = adverse_move_fraction(side, entry_spot_mid, current_spot_mid)
    except ValueError:
        return False
    return adverse >= threshold


def is_quote_expired(
    placed_ts_ms: int, now_ms: int, ttl_ms: int = MAX_QUOTE_TTL_MS
) -> bool:
    """Strict max quote TTL; exactly ttl_ms old is expired."""
    return int(now_ms) - int(placed_ts_ms) >= int(ttl_ms)