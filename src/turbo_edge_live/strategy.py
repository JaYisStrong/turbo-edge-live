"""Allowed live strategies: fair_value_maker and late-window window_lock.

fair_value_maker restrictions are enforced in code (ported from turbo-edge):
- assets BTC, DOGE, XRP, SOL only (never ETH);
- stage_early window 15s-450s; both books must be two-sided;
- favored ask in [0.52, 0.75], spread >= 0.01;
- passive maker limit at best_bid + 2*tick for spread >= 0.04 when below ask,
  otherwise best_bid + tick, strictly below favored ask;
- p_model - limit >= 0.025 with Pace Boost disabled;
- exactly 5 shares per fair_value_maker order; window_lock uses configured shares.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from turbo_edge_live.config import DEFAULT_WINDOW_LOCK_SHARES
from turbo_edge_live.domain import ALLOWED_ASSETS, OrderPlan, Side, Stage, Strategy, Window
from turbo_edge_live.money import CENT
from turbo_edge_live.orderbook import OrderBook, favored_side
from turbo_edge_live.volatility import normal_cdf, sigma_remaining

STAGE_EARLY_MS = (15_000, 450_000)
STAGE_LOCK_MS = (450_000, 855_000)
WINDOW_SECONDS = 900
SHARES = 5
PACE_BOOST_ENABLED = False
FAIR_VALUE_ASK_RANGE = (Decimal("0.52"), Decimal("0.75"))
FAIR_VALUE_MIN_EDGE = Decimal("0.025")
FAIR_VALUE_MIN_SPREAD = Decimal("0.01")
FLAT_STRIKE_MIN_MOVE = Decimal("0.0012")
WINDOW_LOCK_MIN_Z = Decimal("1.00")
WINDOW_LOCK_LATE_MIN_Z = Decimal("0.85")
WINDOW_LOCK_LATE_TIER_MS = 660_000
WINDOW_LOCK_HIGH_ASK_THRESHOLD = Decimal("0.81")
WINDOW_LOCK_HIGH_ASK_MIN_Z = Decimal("1.10")
WINDOW_LOCK_MIN_ASK = Decimal("0.72")
WINDOW_LOCK_MAX_ASK = Decimal("0.83")
WINDOW_LOCK_DOGE_MAX_ASK = Decimal("0.81")
WINDOW_LOCK_DOGE_Z_PENALTY = Decimal("0.20")
WINDOW_LOCK_MAX_SPREAD = Decimal("0.02")
WINDOW_LOCK_MIN_NET_EDGE = Decimal("0.04")
WINDOW_LOCK_SHARES = DEFAULT_WINDOW_LOCK_SHARES
TAKER_FEE_RATES: dict[str, Decimal] = {
    "BTC": Decimal("0.05"),
    "DOGE": Decimal("0.01"),
    "XRP": Decimal("0.01"),
    "SOL": Decimal("0.01"),
}
DEFAULT_TAKER_FEE_RATE = Decimal("0.01")
TAKER_FEE_USD_QUANTUM = Decimal("0.00001")


def taker_fee_per_share(shares: int, price: Decimal, asset: str = "") -> Decimal:
    """Per-share taker fee in price units, matching Polymarket's fee formula."""
    rate = TAKER_FEE_RATES.get(asset, DEFAULT_TAKER_FEE_RATE)
    fee_usd = (
        Decimal(int(shares)) * rate * price * (Decimal("1") - price)
    ).quantize(TAKER_FEE_USD_QUANTUM, rounding=ROUND_HALF_UP)
    return fee_usd / Decimal(int(shares))


@dataclass(frozen=True, slots=True)
class StrategyInput:
    asset: str
    window: Window
    now_ms: int
    spot_mid: Decimal
    s0: Decimal
    books: dict[Side, OrderBook]
    sigma_1m: float | None
    ticks: dict[Side, Decimal] | None = None


def flat_strike_filter(spot_mid: Decimal, s0: Decimal) -> bool:
    """Return True when the signal must be skipped (strike is too flat)."""
    if not spot_mid.is_finite() or not s0.is_finite():
        return True
    if s0 <= 0 or spot_mid <= 0:
        return True
    move = abs(spot_mid - s0) / s0
    return move < FLAT_STRIKE_MIN_MOVE


def _tick(inp: StrategyInput, side: Side) -> Decimal:
    if inp.ticks is not None:
        tick = inp.ticks.get(side)
        if tick is not None and tick > 0:
            return tick
    return CENT


def evaluate_fair_value_maker(inp: StrategyInput) -> OrderPlan | None:
    """Evaluate fair_value_maker (ported from turbo-edge); return None if any gate fails."""
    if inp.asset not in ALLOWED_ASSETS:
        return None
    elapsed_ms = inp.now_ms - inp.window.t_start_ms
    if not (STAGE_EARLY_MS[0] <= elapsed_ms <= STAGE_EARLY_MS[1]):
        return None
    if not inp.spot_mid.is_finite() or not inp.s0.is_finite():
        return None
    if inp.spot_mid <= 0 or inp.s0 <= 0:
        return None
    if inp.sigma_1m is None or inp.sigma_1m <= 0 or not math.isfinite(inp.sigma_1m):
        return None
    up_book = inp.books.get(Side.UP)
    down_book = inp.books.get(Side.DOWN)
    if (
        up_book is None
        or down_book is None
        or not up_book.is_two_sided()
        or not down_book.is_two_sided()
    ):
        return None
    favored = favored_side(up_book, down_book)
    if favored is None:
        return None
    side, favored_ask = favored
    if not (FAIR_VALUE_ASK_RANGE[0] <= favored_ask <= FAIR_VALUE_ASK_RANGE[1]):
        return None
    book = inp.books[side]
    best_bid = book.best_bid()
    if best_bid is None:
        return None
    spread = favored_ask - best_bid
    if spread < FAIR_VALUE_MIN_SPREAD:
        return None
    tick = _tick(inp, side)
    limit = best_bid + tick
    if spread >= Decimal("0.04"):
        improved_limit = best_bid + (Decimal("2") * tick)
        if improved_limit < favored_ask:
            limit = improved_limit
    if limit <= 0 or limit >= favored_ask:
        return None
    elapsed_sec = elapsed_ms / 1000.0
    tau = WINDOW_SECONDS - elapsed_sec
    sigma_rem = sigma_remaining(inp.sigma_1m, tau)
    if sigma_rem is None or sigma_rem <= 0:
        return None
    ratio = float(inp.spot_mid / inp.s0)
    if ratio <= 0:
        return None
    x = math.log(ratio)
    z = side.direction * x / sigma_rem
    p_model = normal_cdf(z)
    edge = Decimal(str(p_model)) - limit
    if edge < FAIR_VALUE_MIN_EDGE:
        return None
    snapshot: dict[str, object] = {
        "strategy": Strategy.FAIR_VALUE_MAKER.value,
        "stage": Stage.STAGE_EARLY.value,
        "asset": inp.asset,
        "window_id": inp.window.window_id,
        "side": side.value,
        "spot_mid": str(inp.spot_mid),
        "s0": str(inp.s0),
        "best_bid": str(best_bid),
        "favored_ask": str(favored_ask),
        "spread": str(spread),
        "tick": str(tick),
        "limit_price": str(limit),
        "shares": SHARES,
        "sigma_1m": inp.sigma_1m,
        "sigma_rem": sigma_rem,
        "x": x,
        "z": z,
        "p_model": p_model,
        "edge": str(edge),
        "min_edge": str(FAIR_VALUE_MIN_EDGE),
        "pace_boost": PACE_BOOST_ENABLED,
        "elapsed_sec": elapsed_sec,
    }
    return OrderPlan(
        strategy=Strategy.FAIR_VALUE_MAKER,
        stage=Stage.STAGE_EARLY,
        side=side,
        limit_price=limit,
        shares=SHARES,
        snapshot=snapshot,
    )


def evaluate_window_lock(
    inp: StrategyInput,
    *,
    max_ask: Decimal = WINDOW_LOCK_MAX_ASK,
    shares: int = WINDOW_LOCK_SHARES,
) -> OrderPlan | None:
    """Late-window taker entry on the favored side; return None if any gate fails."""
    if inp.asset not in ALLOWED_ASSETS:
        return None
    shares = int(shares)
    if shares < 5:
        return None
    elapsed_ms = inp.now_ms - inp.window.t_start_ms
    if not (STAGE_LOCK_MS[0] <= elapsed_ms <= STAGE_LOCK_MS[1]):
        return None
    if not inp.spot_mid.is_finite() or not inp.s0.is_finite():
        return None
    if inp.spot_mid <= 0 or inp.s0 <= 0:
        return None
    if inp.sigma_1m is None or inp.sigma_1m <= 0 or not math.isfinite(inp.sigma_1m):
        return None
    up_book = inp.books.get(Side.UP)
    down_book = inp.books.get(Side.DOWN)
    if up_book is None or down_book is None:
        return None
    favored = favored_side(up_book, down_book)
    if favored is None:
        return None
    side, favored_ask = favored
    if not isinstance(max_ask, Decimal):
        max_ask = Decimal(str(max_ask))
    if not max_ask.is_finite():
        return None
    effective_max_ask = min(
        max_ask,
        WINDOW_LOCK_DOGE_MAX_ASK if inp.asset == "DOGE" else WINDOW_LOCK_MAX_ASK,
    )
    if not (WINDOW_LOCK_MIN_ASK <= favored_ask <= effective_max_ask):
        return None
    book = inp.books[side]
    best_bid = book.best_bid()
    if best_bid is None:
        return None
    spread = favored_ask - best_bid
    if spread > WINDOW_LOCK_MAX_SPREAD:
        return None
    top_size = int(book.asks.get(favored_ask, 0))
    if top_size < shares:
        return None
    ratio = float(inp.spot_mid / inp.s0)
    if ratio <= 0:
        return None
    x = math.log(ratio)
    if x == 0:
        return None
    direction = Side.UP if x > 0 else Side.DOWN
    if side is not direction:
        return None
    elapsed_sec = elapsed_ms / 1000.0
    tau = WINDOW_SECONDS - elapsed_sec
    sigma_rem = sigma_remaining(inp.sigma_1m, tau)
    if sigma_rem is None or sigma_rem <= 0:
        return None
    z = direction.direction * x / sigma_rem
    required_z = (
        WINDOW_LOCK_MIN_Z
        if elapsed_ms < WINDOW_LOCK_LATE_TIER_MS
        else WINDOW_LOCK_LATE_MIN_Z
    )
    if favored_ask > WINDOW_LOCK_HIGH_ASK_THRESHOLD:
        required_z = max(required_z, WINDOW_LOCK_HIGH_ASK_MIN_Z)
    if inp.asset == "DOGE":
        required_z += WINDOW_LOCK_DOGE_Z_PENALTY
    if not math.isfinite(z) or Decimal(str(z)) < required_z:
        return None
    p_model = normal_cdf(z)
    taker_fee = taker_fee_per_share(shares, favored_ask, inp.asset)
    net_edge = Decimal(str(p_model)) - favored_ask - taker_fee
    if net_edge < WINDOW_LOCK_MIN_NET_EDGE:
        return None
    snapshot: dict[str, object] = {
        "strategy": Strategy.WINDOW_LOCK.value,
        "stage": Stage.STAGE_LOCK.value,
        "asset": inp.asset,
        "window_id": inp.window.window_id,
        "side": direction.value,
        "spot_mid": str(inp.spot_mid),
        "s0": str(inp.s0),
        "favored_ask": str(favored_ask),
        "favored_ask_size": top_size,
        "best_bid": str(best_bid),
        "spread": str(spread),
        "limit_price": str(favored_ask),
        "shares": shares,
        "sigma_1m": inp.sigma_1m,
        "sigma_rem": sigma_rem,
        "x": x,
        "z": z,
        "min_z": str(required_z),
        "p_model": p_model,
        "taker_fee": str(taker_fee),
        "net_edge": str(net_edge),
        "min_net_edge": str(WINDOW_LOCK_MIN_NET_EDGE),
        "min_ask": str(WINDOW_LOCK_MIN_ASK),
        "max_ask": str(effective_max_ask),
        "elapsed_ms": elapsed_ms,
        "elapsed_sec": elapsed_sec,
        "post_only": False,
        "taker": True,
    }
    return OrderPlan(
        strategy=Strategy.WINDOW_LOCK,
        stage=Stage.STAGE_LOCK,
        side=direction,
        limit_price=favored_ask,
        shares=shares,
        snapshot=snapshot,
    )


# Compatibility alias for concise callers/tests.
evaluate = evaluate_fair_value_maker