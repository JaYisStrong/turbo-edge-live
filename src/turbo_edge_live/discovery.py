"""Gamma market discovery and resolution parsing for 15-minute Up/Down windows."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx

from turbo_edge_live.config import DEFAULT_GAMMA_URL
from turbo_edge_live.domain import ALLOWED_ASSETS, Side, Window

WINDOW_SECONDS = 900
PREFETCH_SECONDS = 60
INITIAL_BACKOFF_SECONDS = 1.0
MAX_BACKOFF_SECONDS = 15.0
OUTCOME_PRICES_SUM_TOLERANCE = Decimal("0.05")


class DiscoveryError(RuntimeError):
    """Gamma discovery failed for one asset/window; the asset must fail closed."""


class MalformedOutcomePrices(DiscoveryError):
    """Gamma returned corrupt/unusable outcomePrices for a resolution check."""


def align_window_start(epoch_sec: int) -> int:
    return int(epoch_sec) - (int(epoch_sec) % WINDOW_SECONDS)


def window_bounds(epoch_sec: int) -> tuple[int, int]:
    start = align_window_start(epoch_sec)
    return start, start + WINDOW_SECONDS


def slug_for(asset: str, t_start: int) -> str:
    return f"{asset.lower()}-updown-15m-{int(t_start)}"


def window_id_for(asset: str, t_start: int) -> str:
    return slug_for(asset, t_start)


def desired_windows(now_sec: int) -> list[tuple[int, int]]:
    """Windows to fetch now, paired with their earliest prefetch time.

    The current window is always included. The next window is only included
    once we are within 60 seconds of its start (prefetch window).
    """
    current, _ = window_bounds(now_sec)
    result: list[tuple[int, int]] = [(current, now_sec)]
    next_start = current + WINDOW_SECONDS
    prefetch_at = next_start - PREFETCH_SECONDS
    if int(now_sec) >= prefetch_at:
        result.append((next_start, prefetch_at))
    return result


def _decode_json_list(value: Any, field: str) -> list[Any]:
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        raise DiscoveryError(f"Gamma {field} is not a JSON list/string: {value!r}")
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise DiscoveryError(f"Gamma {field} is not valid JSON") from exc
    if not isinstance(decoded, list):
        raise DiscoveryError(f"Gamma {field} JSON must be a list")
    return decoded


@dataclass(frozen=True, slots=True)
class GammaEvent:
    slug: str
    title: str
    up_token_id: str
    down_token_id: str
    condition_id: str


def parse_gamma_event(event: dict[str, Any], asset: str, t_start: int) -> GammaEvent:
    if not isinstance(event, dict):
        raise DiscoveryError("Gamma event must be a JSON object")
    markets = event.get("markets")
    if not isinstance(markets, list) or not markets:
        raise DiscoveryError(f"Gamma event for {asset} has no markets")
    market = markets[0]
    if not isinstance(market, dict):
        raise DiscoveryError(f"Gamma market for {asset} is malformed")
    token_ids = _decode_json_list(market.get("clobTokenIds"), "clobTokenIds")
    outcomes = _decode_json_list(market.get("outcomes"), "outcomes")
    if len(token_ids) != len(outcomes):
        raise DiscoveryError(f"Gamma token/outcome length mismatch for {asset}")
    by_outcome: dict[str, str] = {}
    for outcome, token_id in zip(outcomes, token_ids, strict=True):
        if not isinstance(outcome, str) or not isinstance(token_id, (str, int)):
            raise DiscoveryError(f"Gamma token/outcome entry malformed for {asset}")
        name = outcome.strip().lower()
        if name in {"up", "down"}:
            if name in by_outcome:
                raise DiscoveryError(f"duplicate {outcome!r} outcome for {asset}")
            by_outcome[name] = str(token_id)
    if "up" not in by_outcome or "down" not in by_outcome:
        raise DiscoveryError(f"Gamma event for {asset} lacks Up/Down outcomes")
    slug = slug_for(asset, t_start)
    raw_slug = event.get("slug")
    if isinstance(raw_slug, str) and raw_slug != slug:
        raise DiscoveryError(f"Gamma slug mismatch: expected {slug}, got {raw_slug}")
    condition_id = market.get("conditionId") or market.get("condition_id") or ""
    if not isinstance(condition_id, str):
        condition_id = ""
    return GammaEvent(
        slug=slug,
        title=str(event.get("title") or slug),
        up_token_id=by_outcome["up"],
        down_token_id=by_outcome["down"],
        condition_id=condition_id,
    )


def window_from_gamma(event: dict[str, Any], asset: str, t_start: int, now_ms: int) -> Window:
    parsed = parse_gamma_event(event, asset, t_start)
    return Window(
        window_id=parsed.slug,
        asset=asset,
        t_start=int(t_start),
        t_end=int(t_start) + WINDOW_SECONDS,
        slug=parsed.slug,
        up_token_id=parsed.up_token_id,
        down_token_id=parsed.down_token_id,
        condition_id=parsed.condition_id,
        created_ts=now_ms,
        updated_ts=now_ms,
    )


def parse_outcome_prices(prices: Any, *, outcomes: Any = None) -> Side | None:
    """Map resolved outcomePrices to winning Side; None if unresolved; raise if malformed."""
    if prices is None:
        raise MalformedOutcomePrices("Gamma outcomePrices is missing")
    try:
        values = prices if isinstance(prices, list) else _decode_json_list(prices, "outcomePrices")
    except DiscoveryError as exc:
        raise MalformedOutcomePrices(str(exc)) from exc
    if len(values) != 2:
        raise MalformedOutcomePrices(f"Gamma outcomePrices must have 2 values: {values!r}")
    parsed: list[Decimal] = []
    for raw in values:
        if isinstance(raw, bool):
            raise MalformedOutcomePrices(f"Gamma outcomePrices value is not numeric: {raw!r}")
        try:
            value = Decimal(str(raw).strip())
        except (InvalidOperation, ValueError) as exc:
            raise MalformedOutcomePrices(f"Gamma outcomePrices value is not numeric: {raw!r}") from exc
        if not value.is_finite() or value < 0 or value > 1:
            raise MalformedOutcomePrices(f"Gamma outcomePrices value out of range: {raw!r}")
        parsed.append(value)
    total = parsed[0] + parsed[1]
    if abs(total - Decimal("1")) > OUTCOME_PRICES_SUM_TOLERANCE:
        raise MalformedOutcomePrices(f"Gamma outcomePrices sum far from 1: {total}")
    up_idx, down_idx = 0, 1
    if outcomes is not None:
        try:
            names = outcomes if isinstance(outcomes, list) else _decode_json_list(outcomes, "outcomes")
        except DiscoveryError as exc:
            raise MalformedOutcomePrices(str(exc)) from exc
        if len(names) != 2:
            raise MalformedOutcomePrices(f"Gamma outcomes must have 2 values: {names!r}")
        norm = [str(n).strip().lower() for n in names]
        if set(norm) != {"up", "down"}:
            raise MalformedOutcomePrices(f"Gamma outcomes must be Up/Down: {names!r}")
        up_idx = norm.index("up")
        down_idx = norm.index("down")
    near_zero = Decimal("0.01")
    near_one = Decimal("0.99")
    if parsed[up_idx] >= near_one and parsed[down_idx] <= near_zero:
        return Side.UP
    if parsed[up_idx] <= near_zero and parsed[down_idx] >= near_one:
        return Side.DOWN
    return None


def parse_outcome_prices_side(prices: Any) -> Side | None:
    """Backward-friendly alias."""
    return parse_outcome_prices(prices)


class AsyncGammaClient:
    """Async Gamma client with bounded retry/backoff; fail closed per call."""

    def __init__(
        self,
        http: httpx.AsyncClient | Any | None = None,
        *,
        base_url: str = DEFAULT_GAMMA_URL,
        max_attempts: int = 4,
        sleep: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        self.http = http
        self._owns_http = http is None
        self.base_url = base_url.rstrip("/")
        self.max_attempts = max(1, int(max_attempts))
        self.sleep = sleep

    async def _client(self) -> httpx.AsyncClient | Any:
        if self.http is None:
            self.http = httpx.AsyncClient(timeout=10.0)
        return self.http

    async def aclose(self) -> None:
        if self._owns_http and self.http is not None:
            await self.http.aclose()
            self.http = None

    async def fetch_event(self, asset: str, t_start: int) -> dict[str, Any]:
        if asset not in ALLOWED_ASSETS:
            raise DiscoveryError(f"unsupported asset: {asset}")
        slug = slug_for(asset, t_start)
        url = f"{self.base_url}/events/slug/{slug}"
        client = await self._client()
        delay = INITIAL_BACKOFF_SECONDS
        last_error = "unknown discovery failure"
        for attempt in range(self.max_attempts):
            try:
                response = await client.get(url)
            except Exception as exc:
                last_error = f"transport error: {exc}"
            else:
                status = int(getattr(response, "status_code", 0))
                if status == 200:
                    try:
                        payload = response.json()
                    except Exception as exc:
                        raise DiscoveryError(f"Gamma invalid JSON for {slug}: {exc}") from exc
                    if not isinstance(payload, dict):
                        raise DiscoveryError(f"Gamma event payload for {slug} is not an object")
                    return payload
                if status == 404:
                    last_error = f"Gamma 404 for {slug}"
                elif status >= 500 or status == 429:
                    last_error = f"Gamma transient HTTP {status} for {slug}"
                else:
                    raise DiscoveryError(f"Gamma HTTP {status} for {slug}")
            if attempt + 1 < self.max_attempts:
                result = self.sleep(delay)
                if asyncio.iscoroutine(result):
                    await result
                delay = min(MAX_BACKOFF_SECONDS, delay * 2.0)
        raise DiscoveryError(last_error)

    async def discover(self, asset: str, t_start: int, now_ms: int) -> Window:
        payload = await self.fetch_event(asset, t_start)
        return window_from_gamma(payload, asset, t_start, now_ms)

    async def fetch_outcome(self, asset: str, t_start: int) -> Side | None:
        payload = await self.fetch_event(asset, t_start)
        markets = payload.get("markets")
        if not isinstance(markets, list) or not markets:
            raise MalformedOutcomePrices(f"Gamma event for {asset} has no markets")
        market = markets[0]
        if not isinstance(market, dict):
            raise MalformedOutcomePrices(f"Gamma market for {asset} is malformed")
        return parse_outcome_prices(market.get("outcomePrices"), outcomes=market.get("outcomes"))
