"""Rolling 1-minute volatility and lognormal signal math."""

from __future__ import annotations

import itertools
import math
import statistics

RETURN_WINDOW = 30
CLOSES_REQUIRED = 31
MIN_SIGMA_1M = 0.0004  # 4 bps/min floor
SIGMA_CONSERVATIVE_MULT = 1.05  # calibrated buffer for short crypto windows


def log_returns(closes: list[float]) -> list[float]:
    """Continuous log returns between consecutive closes."""
    result: list[float] = []
    for previous, current in itertools.pairwise(closes):
        if previous <= 0 or current <= 0:
            return []
        result.append(math.log(current / previous))
    return result


def compute_sigma_1m(returns: list[float]) -> float | None:
    """Sample stdev (ddof=1) of the last 30 completed 1m log returns, floored at MIN_SIGMA_1M."""
    if len(returns) < RETURN_WINDOW:
        return None
    window = returns[-RETURN_WINDOW:]
    if any(not math.isfinite(value) for value in window):
        return None
    sigma = statistics.stdev(window)
    if not math.isfinite(sigma) or sigma <= 0:
        return None
    return max(sigma, MIN_SIGMA_1M)


def sigma_remaining(sigma_1m: float | None, tau_seconds: float) -> float | None:
    """sigma_rem = sigma_1m * SIGMA_CONSERVATIVE_MULT * sqrt(tau / 60) for positive tau."""
    if sigma_1m is None or not math.isfinite(sigma_1m) or sigma_1m <= 0:
        return None
    if tau_seconds <= 0:
        return None
    value = sigma_1m * SIGMA_CONSERVATIVE_MULT * math.sqrt(tau_seconds / 60.0)
    if not math.isfinite(value) or value <= 0:
        return None
    return value


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def compute_signal_metrics(ratio: float, sigma_rem: float) -> dict[str, float]:
    """Return x, z, and p_model = Phi(z) for price ratio spot/S0."""
    x = math.log(ratio)
    z = x / sigma_rem
    return {"x": x, "z": z, "p_model": normal_cdf(z)}


def closes_to_sigma(closes: list[float]) -> float | None:
    return compute_sigma_1m(log_returns(closes))