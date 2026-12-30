"""Strict Polymarket CLOB V2 gateway around the official ``polymarket-client`` SDK.

All maker orders follow the safety pipeline:
1. explicit public preflight GETs for ``/tick-size``, ``/fee-rate`` and
   ``/neg-risk`` before signing;
2. exact Decimal floor to the market tick;
3. never cross the spread (post-only bid strictly below best ask);
4. sign via the SDK with ``post_only=True`` and verify every signed field;
5. submit once; on request timeout reconcile candidate order IDs via
   ``get_order`` before any retry, and never blind-retry.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx
from polymarket import AsyncSecureClient
from polymarket.errors import (
    ConnectionLostError,
    PolymarketError,
    RateLimitError,
    RequestRejectedError,
    TransportError,
)
from polymarket.errors import TimeoutError as PmTimeoutError
from polymarket.models.clob.api_key import ApiKeyCreds
from polymarket.models.clob.orders import SignedOrder

from turbo_edge_live.config import DEFAULT_CLOB_URL, Settings
from turbo_edge_live.keys import wallet_address
from turbo_edge_live.money import floor_to_tick, order_cost_micro, shares_to_micro
from turbo_edge_live.order_id import OrderIdCandidates, compute_order_ids

CHAIN_ID = 137
CTF_EXCHANGE_ADDRESS = "0xE111180000d2663C0091e4f400237545B87B996B"
NEG_RISK_EXCHANGE_ADDRESS = "0xe2222d279d744050d28e00520010520000310F59"
PUSD_ADDRESS = "0xC011a7E12a19f7B1f670d46F03B03f3342E82DFB"
PUSD_BALANCE_OF_SELECTOR = "70a08231"
SUPPORTED_TICKS: frozenset[Decimal] = frozenset(
    {
        Decimal("0.1"),
        Decimal("0.01"),
        Decimal("0.005"),
        Decimal("0.0025"),
        Decimal("0.001"),
        Decimal("0.0001"),
    }
)
MAX_POST_ATTEMPTS = 2


class GatewayError(RuntimeError):
    """Gateway/API failure that is not an order rejection."""


class PreflightError(GatewayError):
    """One of /tick-size, /fee-rate, /neg-risk failed or was malformed."""


class OrderValidationError(GatewayError):
    """Order failed local strict-maker validation before signing/posting."""


@dataclass(frozen=True, slots=True)
class Preflight:
    token_id: str
    tick_size: Decimal
    fee_rate_bps: int
    fee_enabled: bool
    neg_risk: bool
    exchange_address: str


@dataclass(frozen=True, slots=True)
class OpenOrderView:
    order_id: str
    token_id: str
    side: str
    price: Decimal
    original_size: Decimal
    size_matched: Decimal
    status: str
    order_type: str
    created_at_ms: int | None = None

    @property
    def remaining_shares(self) -> Decimal:
        remaining = self.original_size - self.size_matched
        return remaining if remaining > 0 else Decimal(0)


@dataclass(frozen=True, slots=True)
class PositionView:
    token_id: str
    condition_id: str
    current_size: Decimal
    avg_price: Decimal
    status: str
    redeemable: bool
    negative_risk: bool = False


@dataclass(frozen=True, slots=True)
class BalanceView:
    balance_micro: int
    allowances: dict[str, int] = field(default_factory=dict)

    def allowance_for(self, spender: str) -> int | None:
        target = spender.lower()
        for address, amount in self.allowances.items():
            if address.lower() == target:
                return int(amount)
        return None


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    token_id: str
    bids: tuple[tuple[Decimal, int], ...]
    asks: tuple[tuple[Decimal, int], ...]
    tick_size: Decimal | None = None
    neg_risk: bool | None = None


@dataclass(frozen=True, slots=True)
class CancelResult:
    canceled: tuple[str, ...]
    not_canceled: dict[str, str]


@dataclass(frozen=True, slots=True)
class OrderAttempt:
    status: str  # accepted | rejected | unknown
    order_id: str | None
    client_order_id: str
    candidate_order_ids: tuple[str, ...]
    exchange_status: str | None = None
    reason: str | None = None
    code: str | None = None
    reconciled: bool = False
    post_attempts: int = 1
    limit_price: Decimal | None = None
    preflight: Preflight | None = None


def _parse_decimal(value: Any, field: str) -> Decimal:
    if isinstance(value, bool):
        raise PreflightError(f"{field} is not numeric")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise PreflightError(f"{field} is not numeric") from exc
    if not dec.is_finite():
        raise PreflightError(f"{field} is not finite")
    return dec


def _datetime_to_ms(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return int(dt.timestamp() * 1000)
    if isinstance(value, (int, float)):
        # Heuristic for epoch seconds; SDK returns datetimes.
        return int(value * 1000) if value < 10_000_000_000 else int(value)
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return int(dt.timestamp() * 1000)
    return None


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        for name in names:
            if name in obj:
                return obj[name]
        return default
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def parse_open_order(raw: Any, fallback_order_id: str | None = None) -> OpenOrderView:
    status = str(_get(raw, "status", default="UNKNOWN") or "UNKNOWN").upper()
    order_type = str(_get(raw, "order_type", "orderType", default="GTC") or "GTC").upper()
    token = _get(raw, "token_id", "asset_id", "assetId", default="")
    order_id = _get(raw, "id", "order_id", "orderId", default=fallback_order_id)
    if not order_id:
        raise GatewayError("open order payload missing order id")
    try:
        price = Decimal(str(_get(raw, "price", default="0")))
        original = Decimal(str(_get(raw, "original_size", "originalSize", "size", default="0")))
        matched = Decimal(str(_get(raw, "size_matched", "sizeMatched", default="0")))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise GatewayError("open order payload has invalid numeric fields") from exc
    return OpenOrderView(
        order_id=str(order_id),
        token_id=str(token),
        side=str(_get(raw, "side", default="BUY")).upper(),
        price=price,
        original_size=original,
        size_matched=matched,
        status=status,
        order_type=order_type,
        created_at_ms=_datetime_to_ms(_get(raw, "created_at", "createdAt")),
    )


def parse_position(raw: Any) -> PositionView:
    try:
        current = Decimal(str(_get(raw, "current_size", "currentSize", "size", default="0")))
        avg = Decimal(str(_get(raw, "avg_price", "avgPrice", default="0")))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise GatewayError("position payload has invalid numeric fields") from exc
    return PositionView(
        token_id=str(_get(raw, "token_id", "asset_id", "assetId", default="")),
        condition_id=str(_get(raw, "condition_id", "conditionId", default="")),
        current_size=current,
        avg_price=avg,
        status=str(_get(raw, "status", default="") or "").upper(),
        redeemable=bool(_get(raw, "redeemable", default=False)),
        negative_risk=bool(_get(raw, "negative_risk", "negativeRisk", default=False)),
    )


def parse_cancel_result(raw: Any) -> CancelResult:
    canceled = tuple(str(x) for x in (_get(raw, "canceled", "cancelled", default=()) or ()))
    raw_not = _get(raw, "not_canceled", "notCanceled", default={}) or {}
    not_canceled = (
        {str(k): str(v) for k, v in raw_not.items()} if isinstance(raw_not, dict) else {}
    )
    return CancelResult(canceled=canceled, not_canceled=not_canceled)


async def _collect_paginator(paginator: Any) -> list[Any]:
    if isinstance(paginator, list):
        return list(paginator)
    if isinstance(paginator, tuple):
        return list(paginator)
    items: list[Any] = []
    iter_items = getattr(paginator, "iter_items", None)
    if iter_items is not None:
        async for item in iter_items():
            items.append(item)
        return items
    if hasattr(paginator, "__aiter__"):
        async for item in paginator:
            items.append(item)
        return items
    raise GatewayError("SDK paginator does not expose an async iterator")


def _encode_balance_of_data(address: str) -> str:
    raw = address[2:] if address.startswith(("0x", "0X")) else address
    if len(raw) != 40:
        raise ValueError("address must be 20-byte hex")
    return "0x" + PUSD_BALANCE_OF_SELECTOR + raw.lower().rjust(64, "0")


async def fetch_onchain_pusd_balance(
    rpc_url: str,
    address: str,
    *,
    http: Any | None = None,
) -> int | None:
    """Read pUSD balanceOf(address) directly from Polygon (micro-USDC).

    Used only as a safe fallback for ``GET /balance-allowance`` returning 0
    immediately after a Polymarket UI deposit. Returns ``None`` on any error.
    """
    if not rpc_url or not address:
        return None
    owns = http is None
    client = http or httpx.AsyncClient(timeout=8.0)
    try:
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "eth_call",
            "params": [
                {
                    "to": PUSD_ADDRESS,
                    "data": _encode_balance_of_data(address),
                },
                "latest",
            ],
        }
        response = await client.post(rpc_url, json=payload)
        if int(getattr(response, "status_code", 0)) != 200:
            return None
        body = response.json()
        if not isinstance(body, dict) or body.get("error") is not None:
            return None
        result = body.get("result")
        if not isinstance(result, str) or not result.startswith("0x"):
            return None
        if result in ("0x", "0x0"):
            return 0
        return int(result, 16)
    except Exception:
        return None
    finally:
        if owns:
            with contextlib.suppress(Exception):
                await client.aclose()


class ClobGateway:
    """Thin, strict wrapper around AsyncSecureClient plus public preflight HTTP."""

    def __init__(
        self,
        client: Any,
        *,
        clob_url: str = DEFAULT_CLOB_URL,
        http: httpx.AsyncClient | Any | None = None,
        owner_address: str | None = None,
        funder_address: str | None = None,
        signature_type: int = 0,
        rpc_url: str | None = None,
        onchain_balance_provider: Callable[[], Any] | None = None,
        chain_id: int = CHAIN_ID,
        timeout_reconcile_delay_s: float = 0.15,
        max_post_attempts: int = MAX_POST_ATTEMPTS,
    ) -> None:
        self.client = client
        self.clob_url = clob_url.rstrip("/")
        self.http = http
        self._owns_http = http is None
        self.owner_address = owner_address
        self.funder_address = funder_address or owner_address
        self.signature_type = int(signature_type)
        self.rpc_url = rpc_url
        self.onchain_balance_provider = onchain_balance_provider
        self.chain_id = chain_id
        self.timeout_reconcile_delay_s = timeout_reconcile_delay_s
        self.max_post_attempts = max(1, int(max_post_attempts))

    async def aclose(self) -> None:
        if self._owns_http and self.http is not None:
            await self.http.aclose()
            self.http = None
        close = getattr(self.client, "close", None)
        if close is not None:
            try:
                result = close()
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                pass

    async def _http_client(self) -> httpx.AsyncClient | Any:
        if self.http is None:
            self.http = httpx.AsyncClient(timeout=10.0)
            self._owns_http = True
        return self.http

    async def _get_json(self, path: str, params: dict[str, str]) -> dict[str, Any]:
        http = await self._http_client()
        url = f"{self.clob_url}{path}"
        try:
            response = await http.get(url, params=params)
        except Exception as exc:
            raise PreflightError(f"GET {path} transport failure: {type(exc).__name__}") from exc
        status = int(getattr(response, "status_code", 0))
        if status != 200:
            raise PreflightError(f"GET {path} failed with HTTP {status}")
        try:
            payload = response.json()
        except Exception as exc:
            raise PreflightError(f"GET {path} returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise PreflightError(f"GET {path} returned non-object JSON")
        return payload

    async def preflight(self, token_id: str) -> Preflight:
        """Fetch /tick-size, /fee-rate, and /neg-risk before signing."""
        if not token_id:
            raise PreflightError("token_id is required")
        params = {"token_id": str(token_id)}
        tick_data, fee_data, neg_data = await asyncio.gather(
            self._get_json("/tick-size", params),
            self._get_json("/fee-rate", params),
            self._get_json("/neg-risk", params),
        )
        try:
            tick = _parse_decimal(tick_data.get("minimum_tick_size"), "minimum_tick_size")
            if tick not in SUPPORTED_TICKS:
                raise PreflightError(f"unsupported tick size: {tick}")
            fee_raw = fee_data.get("base_fee")
            if fee_raw is None:
                fee_raw = fee_data.get("fee_rate_bps", fee_data.get("fee_rate", 0))
            if isinstance(fee_raw, bool):
                raise PreflightError("fee-rate base_fee is not numeric")
            fee_rate = int(Decimal(str(fee_raw)))
            if fee_rate < 0:
                raise PreflightError("fee-rate base_fee is negative")
            neg_risk = neg_data.get("neg_risk")
            if not isinstance(neg_risk, bool):
                raise PreflightError("neg-risk response missing boolean neg_risk")
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise PreflightError("malformed preflight numeric field") from exc
        exchange = NEG_RISK_EXCHANGE_ADDRESS if neg_risk else CTF_EXCHANGE_ADDRESS
        return Preflight(
            token_id=str(token_id),
            tick_size=tick,
            fee_rate_bps=fee_rate,
            fee_enabled=fee_rate > 0,
            neg_risk=neg_risk,
            exchange_address=exchange,
        )

    @staticmethod
    def _verify_signed_order(
        signed: SignedOrder,
        *,
        token_id: str,
        limit_price: Decimal,
        shares: int | Decimal,
        side: str = "BUY",
        expected_owner: str | None = None,
        expected_signer: str | None = None,
        signature_type: int = 0,
        expect_post_only: bool = True,
    ) -> None:
        if side not in ("BUY", "SELL"):
            raise OrderValidationError(f"unsupported signed order side: {side}")
        if expect_post_only and getattr(signed, "post_only", None) is not True:
            raise OrderValidationError("signed order is not post_only=True")
        if getattr(signed, "side", None) != side:
            raise OrderValidationError(f"signed order side is not {side}")
        if getattr(signed, "order_type", None) != "GTC":
            raise OrderValidationError("signed order type is not GTC")
        if str(getattr(signed, "token_id", "")) != str(token_id):
            raise OrderValidationError("signed order token_id mismatch")
        maker = str(getattr(signed, "maker", "")).lower()
        signer = str(getattr(signed, "signer", "")).lower()
        actual_type = int(getattr(signed, "signature_type", -1))
        if actual_type != int(signature_type):
            label = {
                0: "EOA(0)",
                1: "Proxy(1)",
                2: "Safe(2)",
                3: "DepositWallet(3)",
            }.get(int(signature_type), str(signature_type))
            raise OrderValidationError(f"signed order signature_type is not {label}")
        if signature_type in (0, 3):
            if not maker or maker != signer:
                raise OrderValidationError(
                    "signed order must have maker == signer for this signature_type"
                )
        else:
            # Proxy/Safe: maker/funder is the wallet; signer is the EOA key.
            if not maker or not signer:
                raise OrderValidationError("signed order missing maker/signer")
            if expected_signer is not None and signer != expected_signer.lower():
                raise OrderValidationError("signed order signer does not match private key")
        if expected_owner is not None and maker != expected_owner.lower():
            raise OrderValidationError("signed order maker/signer does not match wallet")
        if side == "BUY":
            expected_maker_amount = order_cost_micro(shares, limit_price)
            expected_taker_amount = shares_to_micro(shares)
        else:
            expected_maker_amount = shares_to_micro(shares)
            expected_taker_amount = order_cost_micro(shares, limit_price)
        if int(getattr(signed, "maker_amount", -1)) != expected_maker_amount:
            raise OrderValidationError(
                "signed order maker_amount mismatch "
                f"(expected {expected_maker_amount}, got {getattr(signed, 'maker_amount', None)})"
            )
        if int(getattr(signed, "taker_amount", -1)) != expected_taker_amount:
            raise OrderValidationError(
                "signed order taker_amount mismatch "
                f"(expected {expected_taker_amount}, got {getattr(signed, 'taker_amount', None)})"
            )
        if int(getattr(signed, "maker_amount", 0)) <= 0:
            raise OrderValidationError("signed order maker_amount must be positive")
        if int(getattr(signed, "taker_amount", 0)) <= 0:
            raise OrderValidationError("signed order taker_amount must be positive")
        # Exact tick check of implied price (maker and taker amounts share 6 decimals).
        if side == "BUY":
            implied = Decimal(int(signed.maker_amount)) / Decimal(int(signed.taker_amount))
        else:
            implied = Decimal(int(signed.taker_amount)) / Decimal(int(signed.maker_amount))
        if implied != limit_price:
            raise OrderValidationError(
                f"signed order implied price {implied} does not equal limit {limit_price}"
            )

    async def place_post_only_buy(
        self,
        *,
        token_id: str,
        price: Decimal | str,
        shares: int,
        best_ask: Decimal | None = None,
        preflight: Preflight | None = None,
        post_only: bool = True,
    ) -> OrderAttempt:
        if int(shares) != 5:
            raise OrderValidationError("live bot enforces exactly 5 shares per order")
        if preflight is not None and preflight.token_id and str(preflight.token_id) != str(token_id):
            raise OrderValidationError("preflight token_id mismatch")
        pf = preflight or await self.preflight(token_id)
        try:
            requested_price = Decimal(str(price))
        except (InvalidOperation, ValueError) as exc:
            raise OrderValidationError(f"invalid bid price: {price!r}") from exc
        if not requested_price.is_finite() or requested_price <= 0 or requested_price > 1:
            raise OrderValidationError(f"bid price out of range: {price!r}")
        limit = floor_to_tick(requested_price, pf.tick_size)
        if limit <= 0:
            raise OrderValidationError("floored bid price is not positive")
        if post_only and best_ask is not None and limit >= Decimal(best_ask):
            raise OrderValidationError(
                f"post-only bid {limit} would cross/equal best ask {best_ask}"
            )

        try:
            signed = await self.client.create_limit_order(
                token_id=str(token_id),
                price=limit,
                size=int(shares),
                side="BUY",
                post_only=post_only,
            )
        except PolymarketError as exc:
            raise GatewayError(f"create_limit_order failed: {type(exc).__name__}: {exc}") from exc
        except Exception as exc:
            raise GatewayError(f"create_limit_order failed: {type(exc).__name__}") from exc

        self._verify_signed_order(
            signed,
            token_id=str(token_id),
            limit_price=limit,
            shares=int(shares),
            expected_owner=self.funder_address or self.owner_address,
            expected_signer=self.owner_address,
            signature_type=self.signature_type,
            expect_post_only=post_only,
        )
        ids = compute_order_ids(signed, pf.exchange_address, self.chain_id)
        return await self._submit_with_reconcile(
            signed=signed,
            ids=ids,
            limit_price=limit,
            preflight=pf,
        )

    async def place_post_only_sell(
        self,
        *,
        token_id: str,
        price: Decimal | str,
        shares: int | Decimal,
        best_bid: Decimal | None = None,
        preflight: Preflight | None = None,
        post_only: bool = True,
    ) -> OrderAttempt:
        if post_only is not True:
            raise OrderValidationError("take-profit sell must use post_only=True")
        try:
            shares_dec = Decimal(str(shares))
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise OrderValidationError(f"invalid sell shares: {shares!r}") from exc
        if not shares_dec.is_finite() or shares_dec <= 0:
            raise OrderValidationError(f"sell shares must be positive: {shares!r}")
        if preflight is not None and preflight.token_id and str(preflight.token_id) != str(token_id):
            raise OrderValidationError("preflight token_id mismatch")
        pf = preflight or await self.preflight(token_id)
        try:
            requested_price = Decimal(str(price))
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise OrderValidationError(f"invalid sell price: {price!r}") from exc
        if not requested_price.is_finite() or requested_price <= 0 or requested_price >= 1:
            raise OrderValidationError(f"sell price out of range (must be in (0, 1)): {price!r}")
        limit = floor_to_tick(requested_price, pf.tick_size)
        if limit <= 0:
            raise OrderValidationError("floored sell price is not positive")
        if limit >= 1:
            raise OrderValidationError("sell price must be strictly below 1")
        if best_bid is not None:
            try:
                bid = Decimal(str(best_bid))
            except (InvalidOperation, ValueError, TypeError) as exc:
                raise OrderValidationError(f"invalid best bid: {best_bid!r}") from exc
            if not bid.is_finite() or limit <= bid:
                raise OrderValidationError(
                    f"post-only sell {limit} would cross/equal best bid {best_bid}"
                )

        sdk_size: int | float = (
            int(shares_dec)
            if shares_dec == shares_dec.to_integral_value()
            else float(shares_dec)
        )
        try:
            signed = await self.client.create_limit_order(
                token_id=str(token_id),
                price=limit,
                size=sdk_size,
                side="SELL",
                post_only=True,
            )
        except PolymarketError as exc:
            raise GatewayError(f"create_limit_order failed: {type(exc).__name__}: {exc}") from exc
        except Exception as exc:
            raise GatewayError(f"create_limit_order failed: {type(exc).__name__}: {exc}") from exc

        self._verify_signed_order(
            signed,
            token_id=str(token_id),
            limit_price=limit,
            shares=shares_dec,
            side="SELL",
            expected_owner=self.funder_address or self.owner_address,
            expected_signer=self.owner_address,
            signature_type=self.signature_type,
            expect_post_only=True,
        )
        ids = compute_order_ids(signed, pf.exchange_address, self.chain_id)
        return await self._submit_with_reconcile(
            signed=signed,
            ids=ids,
            limit_price=limit,
            preflight=pf,
        )

    async def _lookup_candidates(
        self, ids: OrderIdCandidates
    ) -> tuple[OpenOrderView | None, str | None]:
        """Query each candidate ID; returns (found_state, lookup_error_type)."""
        for order_id in ids.candidates:
            try:
                state = await self.get_order(order_id)
            except Exception as exc:
                return None, type(exc).__name__
            if state is not None:
                return state, None
        return None, None

    async def _submit_with_reconcile(
        self,
        *,
        signed: SignedOrder,
        ids: OrderIdCandidates,
        limit_price: Decimal,
        preflight: Preflight,
    ) -> OrderAttempt:
        attempts = 0
        while attempts < self.max_post_attempts:
            attempts += 1
            try:
                response = await self.client.post_order(signed)
            except RequestRejectedError as exc:
                if int(getattr(exc, "status", 0)) < 500:
                    return OrderAttempt(
                        status="rejected",
                        order_id=None,
                        client_order_id=ids.primary,
                        candidate_order_ids=ids.candidates,
                        reason=str(exc),
                        code=getattr(exc, "code", None) or f"http_{getattr(exc, 'status', 'error')}",
                        post_attempts=attempts,
                        limit_price=limit_price,
                        preflight=preflight,
                    )
                ambiguous = True
            except RateLimitError as exc:
                return OrderAttempt(
                    status="rejected",
                    order_id=None,
                    client_order_id=ids.primary,
                    candidate_order_ids=ids.candidates,
                    reason=str(exc),
                    code="rate_limited",
                    post_attempts=attempts,
                    limit_price=limit_price,
                    preflight=preflight,
                )
            except (TransportError, ConnectionLostError, PmTimeoutError, httpx.TransportError, TimeoutError, OSError):
                ambiguous = True
            except PolymarketError as exc:
                return OrderAttempt(
                    status="unknown",
                    order_id=None,
                    client_order_id=ids.primary,
                    candidate_order_ids=ids.candidates,
                    reason=f"{type(exc).__name__}: {exc}",
                    post_attempts=attempts,
                    limit_price=limit_price,
                    preflight=preflight,
                )
            else:
                ambiguous = False
                ok = getattr(response, "ok", None)
                if ok is False:
                    return OrderAttempt(
                        status="rejected",
                        order_id=None,
                        client_order_id=ids.primary,
                        candidate_order_ids=ids.candidates,
                        reason=str(getattr(response, "message", "order rejected")),
                        code=str(getattr(response, "code", "rejected")),
                        post_attempts=attempts,
                        limit_price=limit_price,
                        preflight=preflight,
                    )
                order_id = getattr(response, "order_id", None)
                if order_id:
                    return OrderAttempt(
                        status="accepted",
                        order_id=str(order_id),
                        client_order_id=ids.primary,
                        candidate_order_ids=ids.candidates,
                        exchange_status=str(getattr(response, "status", "ACCEPTED")),
                        post_attempts=attempts,
                        limit_price=limit_price,
                        preflight=preflight,
                    )
                return OrderAttempt(
                    status="unknown",
                    order_id=None,
                    client_order_id=ids.primary,
                    candidate_order_ids=ids.candidates,
                    reason="post_order returned neither accepted order_id nor rejection",
                    post_attempts=attempts,
                    limit_price=limit_price,
                    preflight=preflight,
                )

            if ambiguous:
                # Reconcile by order ID BEFORE any retry. A lookup failure means
                # we do not know whether the first post landed: stop, never retry.
                if self.timeout_reconcile_delay_s > 0:
                    await asyncio.sleep(self.timeout_reconcile_delay_s)
                state, lookup_error = await self._lookup_candidates(ids)
                if lookup_error is not None:
                    return OrderAttempt(
                        status="unknown",
                        order_id=None,
                        client_order_id=ids.primary,
                        candidate_order_ids=ids.candidates,
                        reason=(
                            f"timeout/transport during submission; order lookup failed "
                            f"({lookup_error}); not retrying"
                        ),
                        post_attempts=attempts,
                        limit_price=limit_price,
                        preflight=preflight,
                    )
                if state is not None:
                    return OrderAttempt(
                        status="accepted",
                        order_id=state.order_id,
                        client_order_id=ids.primary,
                        candidate_order_ids=ids.candidates,
                        exchange_status=state.status,
                        reason="reconciled order after submission timeout/transport failure",
                        reconciled=True,
                        post_attempts=attempts,
                        limit_price=limit_price,
                        preflight=preflight,
                    )
                # All candidate lookups returned not found; safe to retry once.
                if attempts >= self.max_post_attempts:
                    return OrderAttempt(
                        status="unknown",
                        order_id=None,
                        client_order_id=ids.primary,
                        candidate_order_ids=ids.candidates,
                        reason="timeout/transport; order not found after reconciliation retries",
                        post_attempts=attempts,
                        limit_price=limit_price,
                        preflight=preflight,
                    )
                continue

        return OrderAttempt(
            status="unknown",
            order_id=None,
            client_order_id=ids.primary,
            candidate_order_ids=ids.candidates,
            reason="submission remained unresolved",
            post_attempts=attempts,
            limit_price=limit_price,
            preflight=preflight,
        )

    async def get_order(self, order_id: str) -> OpenOrderView | None:
        try:
            raw = await self.client.get_order(order_id=str(order_id))
        except RequestRejectedError as exc:
            if int(getattr(exc, "status", 0)) == 404:
                return None
            raise
        if raw is None:
            return None
        return parse_open_order(raw, fallback_order_id=str(order_id))

    async def list_open_orders(self) -> list[OpenOrderView]:
        paginator = self.client.list_open_orders()
        if hasattr(paginator, "__await__"):
            paginator = await paginator
        rows = await _collect_paginator(paginator)
        return [parse_open_order(row) for row in rows]

    async def get_positions(self) -> list[PositionView]:
        paginator = self.client.list_positions()
        if hasattr(paginator, "__await__"):
            paginator = await paginator
        rows = await _collect_paginator(paginator)
        return [parse_position(row) for row in rows]

    async def _onchain_pusd_balance(self) -> int:
        if not self.funder_address:
            return 0
        try:
            if self.onchain_balance_provider is not None:
                value = self.onchain_balance_provider()
                if inspect.isawaitable(value):
                    value = await value
                return max(0, int(value))
            if self.rpc_url:
                value = await fetch_onchain_pusd_balance(self.rpc_url, self.funder_address)
                return max(0, int(value)) if value is not None else 0
        except Exception:
            return 0
        return 0

    async def get_balance_allowance(self) -> BalanceView:
        raw = await self.client.get_balance_allowance(asset_type="COLLATERAL")
        try:
            balance = int(_get(raw, "balance", default=0))
        except (ValueError, TypeError) as exc:
            raise GatewayError("balance payload invalid") from exc
        raw_allowances = _get(raw, "allowances", default={}) or {}
        allowances: dict[str, int] = {}
        if isinstance(raw_allowances, dict):
            for key, value in raw_allowances.items():
                try:
                    allowances[str(key)] = int(value)
                except (ValueError, TypeError):
                    continue
        if balance == 0:
            # CLOB /balance-allowance can lag behind a Polymarket UI deposit.
            # Fall back to on-chain pUSD balance on the funder wallet so a
            # funded account is never misread as $0.
            fallback = await self._onchain_pusd_balance()
            if fallback > 0:
                balance = fallback
        return BalanceView(balance_micro=balance, allowances=allowances)

    async def get_midpoint(self, token_id: str) -> Decimal:
        raw = await self.client.get_midpoint(token_id=str(token_id))
        try:
            mid = raw if isinstance(raw, Decimal) else Decimal(str(raw))
        except (InvalidOperation, ValueError) as exc:
            raise GatewayError("invalid midpoint response") from exc
        if not mid.is_finite() or mid < 0 or mid > 1:
            raise GatewayError(f"midpoint out of range: {raw!r}")
        return mid

    async def get_order_book(self, token_id: str) -> BookSnapshot:
        raw = await self.client.get_order_book(token_id=str(token_id))
        levels_bids = _get(raw, "bids", default=()) or ()
        levels_asks = _get(raw, "asks", default=()) or ()
        bids: list[tuple[Decimal, int]] = []
        asks: list[tuple[Decimal, int]] = []
        for dest, levels in ((bids, levels_bids), (asks, levels_asks)):
            for level in levels:
                price = Decimal(str(_get(level, "price", default="0")))
                size_dec = Decimal(str(_get(level, "size", default="0")))
                if price > 0 and size_dec > 0:
                    size_int = int(size_dec)
                    if size_int <= 0:
                        size_int = 1
                    dest.append((price, size_int))
        tick_raw = _get(raw, "tick_size", "tickSize")
        neg_raw = _get(raw, "neg_risk", "negRisk")
        return BookSnapshot(
            token_id=str(token_id),
            bids=tuple(bids),
            asks=tuple(asks),
            tick_size=Decimal(str(tick_raw)) if tick_raw is not None else None,
            neg_risk=bool(neg_raw) if neg_raw is not None else None,
        )

    async def cancel_all(self) -> CancelResult:
        raw = await self.client.cancel_all()
        return parse_cancel_result(raw)

    async def cancel_orders(self, order_ids: list[str] | tuple[str, ...]) -> CancelResult:
        ids = [str(oid) for oid in order_ids if str(oid)]
        if not ids:
            return CancelResult(canceled=(), not_canceled={})
        if len(ids) == 1:
            raw = await self.client.cancel_order(order_id=ids[0])
        else:
            raw = await self.client.cancel_orders(order_ids=ids)
        return parse_cancel_result(raw)

    async def send_order_heartbeat(self, heartbeat_id: str = "") -> str:
        result = await self.client.send_order_heartbeat(heartbeat_id=heartbeat_id)
        hb_id = _get(result, "heartbeat_id", "heartbeatId")
        if not isinstance(hb_id, str) or not hb_id:
            raise GatewayError("heartbeat response missing heartbeat_id")
        return hb_id


def _client_create_kwargs(
    *,
    private_key: str,
    funder: str,
    signature_type: int,
    credentials: ApiKeyCreds,
    create_fn: Any,
) -> dict[str, Any]:
    """Build kwargs compatible with both legacy (funder/signature_type) and
    current (wallet + inferred wallet type) Polymarket SDK clients."""
    kwargs: dict[str, Any] = {
        "private_key": private_key,
        "credentials": credentials,
    }
    try:
        params = inspect.signature(create_fn).parameters
    except (TypeError, ValueError):
        params = {}
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    names = set(params)
    if accepts_kwargs or "wallet" in names:
        kwargs["wallet"] = funder
    if accepts_kwargs or "funder" in names:
        kwargs["funder"] = funder
    if accepts_kwargs or "signature_type" in names:
        kwargs["signature_type"] = int(signature_type)
    if "wallet" not in kwargs and "funder" not in kwargs:
        # Unknown client shape: best effort funder keyword.
        kwargs["funder"] = funder
    return kwargs


async def create_client(settings: Settings) -> AsyncSecureClient:
    private_key, api_key, api_secret, passphrase, _rpc = settings.require_trading_credentials()
    # L2 credentials are always derived/used with the signer PRIVATE_KEY.
    _owner = wallet_address(private_key)
    funder = settings.require_funder_address()
    credentials = ApiKeyCreds(key=api_key, secret=api_secret, passphrase=passphrase)
    kwargs = _client_create_kwargs(
        private_key=private_key,
        funder=funder,
        signature_type=settings.signature_type,
        credentials=credentials,
        create_fn=AsyncSecureClient.create,
    )
    return await AsyncSecureClient.create(**kwargs)


async def create_gateway(settings: Settings) -> ClobGateway:  # pragma: no cover - network boundary
    private_key, _api_key, _api_secret, _passphrase, _rpc = settings.require_trading_credentials()
    client = await create_client(settings)
    return ClobGateway(
        client,
        clob_url=settings.clob_url,
        owner_address=wallet_address(private_key),
        funder_address=settings.require_funder_address(),
        signature_type=settings.signature_type,
        rpc_url=settings.polygon_rpc_url,
    )
