"""Fixed-point money and exact price-tick arithmetic.

Balances and costs are integer micro-USDC (1 USDC = 1_000_000 micro).
Prices are Decimal values; tactical order prices are floored to the market's
exact Decimal tick increment.
"""

from __future__ import annotations

from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal, InvalidOperation

MICRO = 1_000_000
TICK = Decimal("0.0001")
CENT = Decimal("0.01")
ONE = Decimal("1")
ZERO = Decimal("0")
MAX_USDC_MICRO = 2**63 - 1


class MoneyError(ValueError):
    """Invalid monetary value."""


def as_decimal(value: Decimal | str | int | float) -> Decimal:
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise MoneyError(f"invalid decimal value: {value!r}") from exc
    if not dec.is_finite():
        raise MoneyError(f"non-finite decimal value: {value!r}")
    return dec


def usd_to_micro(value: Decimal | str | int | float) -> int:
    """Convert a USD amount to integer micro-USDC, rounded half-up at 1e-6."""
    dec = as_decimal(value)
    return int((dec * MICRO).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def micro_to_usd(micro: int) -> Decimal:
    return Decimal(int(micro)) / MICRO


def format_usdc(micro: int) -> str:
    """Format integer micro-USDC as a fixed 6-decimal USD string for reports."""
    sign = "-" if micro < 0 else ""
    absolute = abs(int(micro))
    whole, frac = divmod(absolute, MICRO)
    return f"{sign}${whole:,}.{frac:06d}"


def floor_to_tick(price: Decimal | str | int | float, tick: Decimal | str | int | float) -> Decimal:
    """Floor a price down to the exact market tick increment using Decimal.

    Never rounds up: a maker bid must not cross the spread due to price rounding.
    """
    p = as_decimal(price)
    t = as_decimal(tick)
    if t <= ZERO:
        raise MoneyError(f"tick must be positive: {tick!r}")
    if p < ZERO:
        raise MoneyError(f"price must be non-negative: {price!r}")
    steps = (p / t).to_integral_value(rounding=ROUND_FLOOR)
    return (steps * t).quantize(t, rounding=ROUND_FLOOR)


def is_on_tick(price: Decimal, tick: Decimal) -> bool:
    if tick <= ZERO or price < ZERO:
        return False
    return price == floor_to_tick(price, tick)


def order_cost_micro(shares: int | Decimal, price: Decimal, *, maker_only: bool = True) -> int:
    """Cash reserve for a buy order: share notional at the limit price.

    This bot is maker-only (post_only) and maker fees are zero, so the reserve is
    principal only. ``maker_only`` is retained for explicitness and future-proofing.
    """
    if shares <= 0:
        raise MoneyError("shares must be positive")
    dec_shares = as_decimal(shares)
    dec_price = as_decimal(price)
    if dec_price < ZERO or dec_price > ONE:
        raise MoneyError(f"price out of range: {price!r}")
    _ = maker_only
    return int((dec_shares * dec_price * MICRO).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def shares_to_micro(shares: Decimal | str | int | float) -> int:
    """Convert whole/fractional outcome shares (redeemable 1 USDC each) to micro-USDC."""
    dec = as_decimal(shares)
    if dec < ZERO:
        raise MoneyError("shares must be non-negative")
    return int((dec * MICRO).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def format_price(price: Decimal) -> str:
    """Canonical, non-scientific price string for DB/log storage."""
    text = format(price.normalize(), "f")
    if "." not in text:
        return text + ".0"
    return text
