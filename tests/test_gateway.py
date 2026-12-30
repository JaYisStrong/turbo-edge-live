from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from polymarket.errors import (
    ConnectionLostError,
    RateLimitError,
    RequestRejectedError,
    TransportError,
)
from polymarket.errors import TimeoutError as PmTimeoutError

from tests.conftest import make_open_order, make_preflight
from turbo_edge_live.config import load_settings
from turbo_edge_live.gateway import (
    CTF_EXCHANGE_ADDRESS,
    NEG_RISK_EXCHANGE_ADDRESS,
    ClobGateway,
    GatewayError,
    OrderValidationError,
    PreflightError,
    _collect_paginator,
    _datetime_to_ms,
    _get,
    _parse_decimal,
    create_client,
    parse_cancel_result,
    parse_open_order,
    parse_position,
)
from turbo_edge_live.order_id import compute_order_ids

OWNER = "0x0000000000000000000000000000000000000001"
TOKEN = "123456789"


class FakeResponse:
    def __init__(self, status: int = 200, payload: Any = None, json_error: bool = False):
        self.status_code = status
        self._payload = payload
        self._json_error = json_error

    def json(self):
        if self._json_error:
            raise ValueError("bad json")
        return self._payload


class PathHttp:
    def __init__(self, responses: dict[str, FakeResponse | Exception]):
        self.responses = responses
        self.calls: list[tuple[str, dict[str, str]]] = []
        self.closed = False

    async def get(self, url: str, params: dict[str, str]):
        self.calls.append((url, params))
        path = "/" + url.rsplit("/", 1)[-1]
        result = self.responses[path]
        if isinstance(result, Exception):
            raise result
        return result

    async def aclose(self) -> None:
        self.closed = True


def make_signed(**overrides: Any):
    values = dict(
        salt=1,
        maker=OWNER,
        signer=OWNER,
        token_id=TOKEN,
        maker_amount=2_250_000,
        taker_amount=5_000_000,
        side="BUY",
        signature_type=0,
        timestamp=1700000000000,
        metadata="0x" + "00" * 32,
        builder="0x" + "00" * 32,
        post_only=True,
        order_type="GTC",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeClobClient:
    def __init__(self) -> None:
        self.signed = make_signed()
        self.create_error: Exception | None = None
        self.create_calls: list[dict[str, Any]] = []
        self.post_responses: list[Any] = []
        self.post_calls: list[Any] = []
        self.get_order_responses: dict[str, Any] = {}
        self.get_order_calls: list[str] = []
        self.open_orders: Any = []
        self.positions: Any = []
        self.balance_response: Any = {"balance": 100_000_000, "allowances": {CTF_EXCHANGE_ADDRESS: 99}}
        self.balance_error: Exception | None = None
        self.midpoint_response: Any = "0.5"
        self.book_response: Any = {}
        self.cancel_all_response: Any = {"canceled": ["a"]}
        self.cancel_order_response: Any = {"canceled": ["a"]}
        self.cancel_orders_response: Any = {"canceled": ["a", "b"]}
        self.heartbeat_response: Any = {"heartbeat_id": "hb1"}
        self.closed = False
        self.close_async = False

    async def create_limit_order(self, **kwargs: Any):
        self.create_calls.append(kwargs)
        if self.create_error is not None:
            raise self.create_error
        return self.signed

    async def post_order(self, signed: Any):
        self.post_calls.append(signed)
        item = self.post_responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def get_order(self, order_id: str):
        self.get_order_calls.append(order_id)
        item = self.get_order_responses.get(order_id)
        if isinstance(item, Exception):
            raise item
        return item

    def list_open_orders(self):
        return self.open_orders

    def list_positions(self):
        return self.positions

    async def get_balance_allowance(self, **kwargs: Any):
        if self.balance_error is not None:
            raise self.balance_error
        return self.balance_response

    async def get_midpoint(self, token_id: str):
        return self.midpoint_response

    async def get_order_book(self, token_id: str):
        return self.book_response

    async def cancel_all(self):
        return self.cancel_all_response

    async def cancel_order(self, order_id: str):
        return self.cancel_order_response

    async def cancel_orders(self, order_ids: list[str]):
        return self.cancel_orders_response

    async def send_order_heartbeat(self, heartbeat_id: str = ""):
        return self.heartbeat_response

    def close(self):
        self.closed = True
        if self.close_async:
            async def _close() -> None:
                return None

            return _close()
        return None


def _http(tick: str = "0.01", base_fee: Any = 1000, neg_risk: Any = False, *, fee_key: str = "base_fee") -> PathHttp:
    fee_payload = {fee_key: base_fee}
    return PathHttp(
        {
            "/tick-size": FakeResponse(200, {"minimum_tick_size": tick}),
            "/fee-rate": FakeResponse(200, fee_payload),
            "/neg-risk": FakeResponse(200, {"neg_risk": neg_risk}),
        }
    )


def test_gateway_helpers_and_parsers() -> None:
    assert _parse_decimal("0.01", "x") == Decimal("0.01")
    assert _parse_decimal(Decimal("2"), "x") == Decimal("2")
    for bad in (True, "NaN", "abc", None, "Infinity"):
        with pytest.raises(PreflightError):
            _parse_decimal(bad, "x")
    assert _datetime_to_ms(None) is None
    aware = datetime(2026, 1, 1, tzinfo=UTC)
    assert _datetime_to_ms(aware) == int(aware.timestamp() * 1000)
    assert _datetime_to_ms(datetime(2026, 1, 1)) == int(aware.timestamp() * 1000)
    assert _datetime_to_ms(1_700_000_000) == 1_700_000_000_000
    assert _datetime_to_ms(1_700_000_000_000) == 1_700_000_000_000
    assert _datetime_to_ms("2026-01-01T00:00:00Z") == int(aware.timestamp() * 1000)
    assert _datetime_to_ms("2026-01-01T00:00:00") == int(aware.timestamp() * 1000)
    assert _datetime_to_ms("not-a-date") is None
    assert _datetime_to_ms([]) is None
    assert _get({"a": 1}, "b", "a") == 1
    assert _get(SimpleNamespace(b=2), "a", "b") == 2
    assert _get(object(), "missing", default="d") == "d"

    parsed = parse_open_order(
        {
            "id": "o1",
            "asset_id": "tok",
            "side": "buy",
            "price": "0.45",
            "original_size": "5",
            "size_matched": "2",
            "status": "live",
            "orderType": "gtc",
            "createdAt": "2026-01-01T00:00:00Z",
        }
    )
    assert parsed.order_id == "o1"
    assert parsed.token_id == "tok"
    assert parsed.side == "BUY"
    assert parsed.remaining_shares == Decimal("3")
    assert parsed.created_at_ms == int(aware.timestamp() * 1000)
    assert parse_open_order({"size_matched": "7"}, fallback_order_id="o2").remaining_shares == 0
    # missing id raises
    with pytest.raises(GatewayError, match="missing order id"):
        parse_open_order({"price": "0.5"})
    with pytest.raises(GatewayError, match="invalid numeric"):
        parse_open_order({"id": "x", "price": "bad"})

    pos = parse_position(
        {
            "assetId": "tok",
            "conditionId": "cond",
            "size": "5",
            "avgPrice": "0.45",
            "redeemable": 1,
            "negativeRisk": 1,
        }
    )
    assert pos.token_id == "tok" and pos.condition_id == "cond"
    assert pos.current_size == Decimal("5") and pos.avg_price == Decimal("0.45")
    assert pos.redeemable and pos.negative_risk and pos.status == ""
    missing_status = parse_position({})
    assert missing_status.token_id == ""
    assert missing_status.status == ""
    with pytest.raises(GatewayError, match="invalid numeric"):
        parse_position({"size": "bad"})

    assert parse_cancel_result({"cancelled": ["x"], "notCanceled": {"y": "no"}}) == parse_cancel_result(
        SimpleNamespace(canceled=["x"], not_canceled={"y": "no"})
    )
    assert parse_cancel_result({"canceled": None, "not_canceled": ["bad"]}).not_canceled == {}
    assert parse_cancel_result({}).canceled == ()


def test_paginator_variants() -> None:
    async def run() -> None:
        assert await _collect_paginator([1]) == [1]
        assert await _collect_paginator((1, 2)) == [1, 2]

        class WithItems:
            async def iter_items(self):
                for i in (3, 4):
                    yield i

        class WithAiter:
            def __aiter__(self):
                async def gen():
                    yield 5

                return gen()

        assert await _collect_paginator(WithItems()) == [3, 4]
        assert await _collect_paginator(WithAiter()) == [5]
        with pytest.raises(GatewayError):
            await _collect_paginator(object())

    asyncio.run(run())


def test_preflight_success_and_variants() -> None:
    async def run(neg: bool = False, fee: Any = 1000, fee_key: str = "base_fee", tick: str = "0.01"):
        client = FakeClobClient()
        http = _http(tick, fee, neg, fee_key=fee_key)
        gw = ClobGateway(client, clob_url="https://clob.example/", http=http)
        pf = await gw.preflight(TOKEN)
        return pf, http

    pf, http = asyncio.run(run())
    assert pf.tick_size == Decimal("0.01")
    assert pf.fee_rate_bps == 1000 and pf.fee_enabled
    assert pf.neg_risk is False and pf.exchange_address == CTF_EXCHANGE_ADDRESS
    assert all(params == {"token_id": TOKEN} for _, params in http.calls)
    assert all(url.startswith("https://clob.example/") for url, _ in http.calls)

    pf, _ = asyncio.run(run(neg=True, fee=0))
    assert pf.neg_risk and not pf.fee_enabled and pf.exchange_address == NEG_RISK_EXCHANGE_ADDRESS
    pf, _ = asyncio.run(run(fee=0, fee_key="fee_rate_bps"))
    assert pf.fee_rate_bps == 0 and not pf.fee_enabled


def test_preflight_errors() -> None:
    async def attempt(http: Any, token: str = TOKEN):
        gw = ClobGateway(FakeClobClient(), http=http)
        return await gw.preflight(token)

    with pytest.raises(PreflightError, match="token_id is required"):
        asyncio.run(attempt(_http(), ""))

    cases = [
        (_http(tick="0.3"), "unsupported tick size"),
        (_http(base_fee=-1), "negative"),
        (_http(base_fee=True), "not numeric"),
        (_http(neg_risk="yes"), "boolean neg_risk"),
        (_http(base_fee="abc"), "malformed preflight numeric"),
        (
            PathHttp({"/tick-size": FakeResponse(500), "/fee-rate": FakeResponse(200, {}), "/neg-risk": FakeResponse(200, {"neg_risk": False})}),
            "HTTP 500",
        ),
        (
            PathHttp({"/tick-size": httpx.ConnectError("x"), "/fee-rate": FakeResponse(200, {}), "/neg-risk": FakeResponse(200, {"neg_risk": False})}),
            "transport failure",
        ),
        (
            PathHttp({"/tick-size": FakeResponse(200, {}, json_error=True), "/fee-rate": FakeResponse(200, {}), "/neg-risk": FakeResponse(200, {"neg_risk": False})}),
            "invalid JSON",
        ),
        (
            PathHttp({"/tick-size": FakeResponse(200, []), "/fee-rate": FakeResponse(200, {}), "/neg-risk": FakeResponse(200, {"neg_risk": False})}),
            "non-object JSON",
        ),
        (
            PathHttp({"/tick-size": FakeResponse(200, {}), "/fee-rate": FakeResponse(200, {}), "/neg-risk": FakeResponse(200, {"neg_risk": False})}),
            "not numeric",
        ),
        (
            PathHttp({"/tick-size": FakeResponse(200, {"minimum_tick_size": "0.01"}), "/fee-rate": FakeResponse(200, {"fee_rate": "bad"}), "/neg-risk": FakeResponse(200, {"neg_risk": False})}),
            "malformed",
        ),
    ]
    for http, pattern in cases:
        with pytest.raises(PreflightError, match=pattern):
            asyncio.run(attempt(http))


def test_verify_signed_order_all_fields() -> None:
    valid = make_signed()
    ClobGateway._verify_signed_order(valid, token_id=TOKEN, limit_price=Decimal("0.45"), shares=5, expected_owner=OWNER)
    bad_cases = [
        ({"post_only": False}, "not post_only"),
        ({"side": "SELL"}, "side is not BUY"),
        ({"order_type": "GTCX"}, "type is not GTC"),
        ({"token_id": "other"}, "token_id mismatch"),
        ({"signer": "0x0000000000000000000000000000000000000002"}, "maker == signer"),
        ({"signature_type": 1}, "signature_type"),
        ({"maker": "0x0000000000000000000000000000000000000002", "signer": "0x0000000000000000000000000000000000000002"}, "does not match wallet"),
        ({"maker_amount": 1}, "maker_amount mismatch"),
        ({"taker_amount": 1}, "taker_amount mismatch"),
        ({"maker_amount": 0, "taker_amount": 0}, "maker_amount mismatch"),
    ]
    for overrides, pattern in bad_cases:
        signed = make_signed(**overrides)
        with pytest.raises(OrderValidationError, match=pattern):
            ClobGateway._verify_signed_order(
                signed,
                token_id=TOKEN,
                limit_price=Decimal("0.45"),
                shares=5,
                expected_owner=OWNER,
            )
    # direct validation failures for non-positive amounts bypassing expected checks
    signed = make_signed()
    with pytest.raises(OrderValidationError):
        ClobGateway._verify_signed_order(signed, token_id=TOKEN, limit_price=Decimal("0.4501"), shares=5)


def test_place_post_only_buy_validation_errors() -> None:
    async def run(**kwargs):
        client = FakeClobClient()
        gw = ClobGateway(client, http=_http())
        return await gw.place_post_only_buy(token_id=kwargs.pop("token_id", TOKEN), price=kwargs.pop("price", "0.45"), shares=kwargs.pop("shares", 5), **kwargs)

    with pytest.raises(OrderValidationError, match="exactly 5 shares"):
        asyncio.run(run(shares=4))
    with pytest.raises(OrderValidationError, match="preflight token_id mismatch"):
        asyncio.run(run(preflight=make_preflight("OTHER")))
    for price, pattern in [
        ("bad", "invalid bid price"),
        ("NaN", "out of range"),
        ("0", "out of range"),
        ("1.1", "out of range"),
    ]:
        with pytest.raises(OrderValidationError, match=pattern):
            asyncio.run(run(price=price))
    with pytest.raises(OrderValidationError, match="cross/equal"):
        asyncio.run(run(price="0.45", best_ask=Decimal("0.45")))
    with pytest.raises(OrderValidationError, match="not positive"):
        client = FakeClobClient()
        gw = ClobGateway(client, http=_http())
        # .05 floored to 0 with tick 0.1
        asyncio.run(gw.place_post_only_buy(token_id=TOKEN, price="0.05", shares=5, preflight=make_preflight(TOKEN, tick="0.1")))


def test_place_post_only_buy_create_errors() -> None:
    async def run(exc: Exception):
        client = FakeClobClient()
        client.create_error = exc
        gw = ClobGateway(client, http=_http())
        return await gw.place_post_only_buy(token_id=TOKEN, price="0.45", shares=5)

    with pytest.raises(GatewayError, match="create_limit_order failed"):
        asyncio.run(run(ValueError("bad")))
    with pytest.raises(GatewayError, match="create_limit_order failed"):
        asyncio.run(run(TransportError("sdk")))


def test_place_post_only_buy_success_and_floor() -> None:
    async def run():
        client = FakeClobClient()
        client.post_responses = [SimpleNamespace(ok=True, order_id="ex1", status="LIVE")]
        gw = ClobGateway(client, clob_url="https://clob.example", http=_http())
        result = await gw.place_post_only_buy(token_id=TOKEN, price="0.4599", shares=5, best_ask=Decimal("0.50"))
        return result, client

    result, client = asyncio.run(run())
    assert result.status == "accepted" and result.order_id == "ex1"
    assert result.limit_price == Decimal("0.45")
    assert result.preflight is not None and result.preflight.token_id == TOKEN
    assert result.exchange_status == "LIVE" and result.post_attempts == 1
    assert client.create_calls[0] == {
        "token_id": TOKEN,
        "price": Decimal("0.45"),
        "size": 5,
        "side": "BUY",
        "post_only": True,
    }
    # exact requested price equal best ask rejected
    # preflight parameter supplied is used without HTTP
    async def with_pf():
        client = FakeClobClient()
        client.post_responses = [SimpleNamespace(ok=True, order_id="ex2", status="ACCEPTED")]
        gw = ClobGateway(client, http=PathHttp({}))
        res = await gw.place_post_only_buy(
            token_id=TOKEN, price="0.45", shares=5, preflight=make_preflight(TOKEN)
        )
        return res
    res = asyncio.run(with_pf())
    assert res.order_id == "ex2"
    assert res.exchange_status == "ACCEPTED"


def test_submission_rejections_and_rate_limits() -> None:
    async def run(exc: Exception):
        client = FakeClobClient()
        client.post_responses = [exc]
        gw = ClobGateway(client, http=_http(), timeout_reconcile_delay_s=0)
        return await gw.place_post_only_buy(token_id=TOKEN, price="0.45", shares=5), client

    res, client = asyncio.run(run(RequestRejectedError("nope", status=400, code="bad")))
    assert res.status == "rejected" and res.order_id is None
    assert res.code == "bad" and res.post_attempts == 1 and res.reason == "nope"
    assert client.post_calls and not client.get_order_calls

    res, _ = asyncio.run(run(RequestRejectedError("nope", status=422)))
    assert res.status == "rejected" and res.code == "http_422"

    res, _ = asyncio.run(run(RateLimitError("slow", retry_after=2)))
    assert res.status == "rejected" and res.code == "rate_limited"
    assert res.post_attempts == 1


def test_submission_response_rejected_unknown_and_no_order_id() -> None:
    async def run(response: Any):
        client = FakeClobClient()
        client.post_responses = [response]
        gw = ClobGateway(client, http=_http(), timeout_reconcile_delay_s=0)
        return await gw.place_post_only_buy(token_id=TOKEN, price="0.45", shares=5), client

    res, client = asyncio.run(run(SimpleNamespace(ok=False, message="no", code="rej")))
    assert res.status == "rejected" and res.code == "rej" and res.reason == "no"
    res, _ = asyncio.run(run(SimpleNamespace(ok=False)))
    assert res.status == "rejected" and res.reason == "order rejected" and res.code == "rejected"
    res, client = asyncio.run(run(SimpleNamespace(ok=True)))
    assert res.status == "unknown" and "neither accepted" in (res.reason or "")
    assert not client.get_order_calls
    res, _ = asyncio.run(run(SimpleNamespace(ok=True, order_id=None)))
    assert res.status == "unknown"


def test_submission_ambiguous_reconciles_found_first_or_second_candidate() -> None:
    async def run(found_index: int):
        client = FakeClobClient()
        ids = compute_order_ids(client.signed, CTF_EXCHANGE_ADDRESS)
        candidates = ids.candidates
        state = make_open_order("found-ex", TOKEN, status="LIVE")
        client.get_order_responses = {
            candidates[0]: RequestRejectedError("missing", status=404),
            candidates[1]: state,
        } if found_index == 1 else {candidates[0]: state}
        client.post_responses = [PmTimeoutError("timed out")]
        gw = ClobGateway(client, http=_http(), timeout_reconcile_delay_s=0)
        res = await gw.place_post_only_buy(token_id=TOKEN, price="0.45", shares=5)
        return res, client, candidates

    res, client, candidates = asyncio.run(run(0))
    assert res.status == "accepted" and res.reconciled and res.order_id == "found-ex"
    assert res.exchange_status == "LIVE" and res.post_attempts == 1
    assert client.get_order_calls == [candidates[0]]
    res, client, candidates = asyncio.run(run(1))
    assert res.reconciled and res.order_id == "found-ex"
    assert client.get_order_calls == list(candidates)


def test_submission_retry_after_not_found_and_exhaustion() -> None:
    async def run(responses: list[Any], get_errors: dict[str, Any] | None = None):
        client = FakeClobClient()
        ids = compute_order_ids(client.signed, CTF_EXCHANGE_ADDRESS)
        client.post_responses = list(responses)
        client.get_order_responses = {
            cid: RequestRejectedError("missing", status=404) for cid in ids.candidates
        }
        if get_errors:
            client.get_order_responses.update(get_errors)
        gw = ClobGateway(client, http=_http(), timeout_reconcile_delay_s=0)
        res = await gw.place_post_only_buy(token_id=TOKEN, price="0.45", shares=5)
        return res, client, ids

    res, client, ids = asyncio.run(
        run([TransportError("x"), SimpleNamespace(ok=True, order_id="second", status="LIVE")])
    )
    assert res.status == "accepted" and res.order_id == "second" and res.post_attempts == 2
    assert len(client.post_calls) == 2
    assert client.get_order_calls == list(ids.candidates)

    res, client, ids = asyncio.run(run([TimeoutError("t1"), TimeoutError("t2")]))
    assert res.status == "unknown" and res.order_id is None and res.post_attempts == 2
    assert "not found after reconciliation" in (res.reason or "")

    res, client, ids = asyncio.run(
        run([ConnectionLostError("lost", code=1006, reason="gone")], get_errors={ids.candidates[0]: RuntimeError("lookup broke")})
    )
    assert res.status == "unknown" and res.post_attempts == 1
    assert "lookup failed" in (res.reason or "") and len(client.post_calls) == 1

    client = FakeClobClient()
    client.post_responses = [RuntimeError("unexpected")]
    gw = ClobGateway(client, http=_http(), timeout_reconcile_delay_s=0)
    with pytest.raises(RuntimeError):
        asyncio.run(gw.place_post_only_buy(token_id=TOKEN, price="0.45", shares=5))


def test_submission_polymarket_error_unknown_and_oserror_ambiguous() -> None:
    async def run(exc: Exception, second: Any = None):
        client = FakeClobClient()
        client.post_responses = [exc] + ([second] if second is not None else [])
        ids = compute_order_ids(client.signed, CTF_EXCHANGE_ADDRESS)
        for cid in ids.candidates:
            client.get_order_responses[cid] = RequestRejectedError("missing", status=404)
        gw = ClobGateway(client, http=_http(), timeout_reconcile_delay_s=0)
        return await gw.place_post_only_buy(token_id=TOKEN, price="0.45", shares=5), client

    res, _client = asyncio.run(run(TransportError("amb"), TimeoutError("second")))
    assert res.status == "unknown" and res.post_attempts == 2
    # non-transport PolymarketError is unknown with one attempt
    from polymarket.errors import PolymarketError

    res, _client = asyncio.run(run(PolymarketError("weird")))
    assert res.status == "unknown" and res.post_attempts == 1
    assert "PolymarketError" in (res.reason or "")
    res, _client = asyncio.run(run(TimeoutError("os timeout"), OSError("x")))
    assert res.status == "unknown"
    # direct generic PolymarketError with no second results in ??? first attempt ambiguous then lookup not found then attempts==MAX => unknown
    # Already covered by two timeouts branch via TransportError above


def test_get_order_and_rest_helpers() -> None:
    async def run():
        client = FakeClobClient()
        client.get_order_responses = {
            "ok": {"id": "ok", "asset_id": TOKEN, "price": "0.5", "size": "5", "status": "LIVE"},
            "none": None,
            "missing": RequestRejectedError("404", status=404),
            "boom": RequestRejectedError("500", status=500),
        }
        gw = ClobGateway(client)
        assert (await gw.get_order("ok")).order_id == "ok"
        assert await gw.get_order("none") is None
        assert await gw.get_order("missing") is None
        with pytest.raises(RequestRejectedError):
            await gw.get_order("boom")

    asyncio.run(run())


def test_list_orders_positions_balance_midpoint_book() -> None:
    async def run():
        client = FakeClobClient()
        client.open_orders = [
            {"id": "o1", "asset_id": TOKEN, "price": "0.45", "original_size": "5", "status": "LIVE"}
        ]
        client.positions = [
            {"asset_id": TOKEN, "condition_id": "c", "size": "5", "avg_price": "0.45"}
        ]
        client.balance_response = {
            "balance": "123",
            "allowances": {CTF_EXCHANGE_ADDRESS.lower(): "99", "bad": object(), "other": 5},
        }
        client.midpoint_response = Decimal("0.47")
        client.book_response = {
            "bids": [
                {"price": "0.45", "size": "5.9"},
                {"price": "0.44", "size": "0.5"},
                {"price": "0", "size": "9"},
                {"price": "0.43", "size": "0"},
            ],
            "asks": [{"price": "0.50", "size": "0.1"}],
            "tickSize": "0.01",
            "negRisk": False,
        }
        gw = ClobGateway(client)
        orders = await gw.list_open_orders()
        positions = await gw.get_positions()
        balance = await gw.get_balance_allowance()
        mid = await gw.get_midpoint(TOKEN)
        book = await gw.get_order_book(TOKEN)
        return orders, positions, balance, mid, book, client

    orders, positions, balance, mid, book, _client = asyncio.run(run())
    assert [o.order_id for o in orders] == ["o1"]
    assert [p.token_id for p in positions] == [TOKEN]
    assert balance.balance_micro == 123
    assert balance.allowance_for(CTF_EXCHANGE_ADDRESS) == 99
    assert balance.allowance_for("missing") is None
    assert mid == Decimal("0.47")
    assert book.bids == ((Decimal("0.45"), 5), (Decimal("0.44"), 1))
    assert book.asks == ((Decimal("0.50"), 1),)
    assert book.tick_size == Decimal("0.01") and book.neg_risk is False


def test_rest_helper_edge_cases() -> None:
    async def run():
        client = FakeClobClient()
        # async coroutine returning list paginator
        async def open_coro():
            return [{"id": "async"}]

        client.list_open_orders = open_coro  # type: ignore[method-assign]
        async def pos_coro():
            return ()

        client.list_positions = pos_coro  # type: ignore[method-assign]
        client.midpoint_response = "bad"
        gw = ClobGateway(client)
        orders = await gw.list_open_orders()
        positions = await gw.get_positions()
        return orders, positions, gw, client

    orders, positions, _gw, _client = asyncio.run(run())
    assert orders[0].order_id == "async" and positions == []

    async def run2():
        client = FakeClobClient()
        client.midpoint_response = "1.2"
        gw = ClobGateway(client)
        with pytest.raises(GatewayError, match="out of range"):
            await gw.get_midpoint(TOKEN)
        client.midpoint_response = "bad"
        with pytest.raises(GatewayError, match="invalid midpoint"):
            await gw.get_midpoint(TOKEN)
        client.midpoint_response = "0"
        assert await gw.get_midpoint(TOKEN) == Decimal("0")
        client.balance_response = {"balance": "bad"}
        with pytest.raises(GatewayError, match="balance payload invalid"):
            await gw.get_balance_allowance()
        client.balance_response = {"balance": 100}
        assert (await gw.get_balance_allowance()).allowances == {}
        client.balance_response = {"balance": 100, "allowances": []}
        assert (await gw.get_balance_allowance()).allowances == {}
        client.balance_error = TransportError("down")
        with pytest.raises(TransportError):
            await gw.get_balance_allowance()
        client.book_response = {"bids": [], "asks": []}
        book = await gw.get_order_book(TOKEN)
        assert book.bids == () and book.asks == () and book.tick_size is None and book.neg_risk is None

    asyncio.run(run2())


def test_cancel_and_heartbeat_wrappers() -> None:
    async def run():
        client = FakeClobClient()
        client.cancel_order_response = {"canceled": ["one"], "not_canceled": {}}
        client.cancel_orders_response = {"canceled": ["a", "b"]}
        gw = ClobGateway(client)
        assert (await gw.cancel_all()).canceled == ("a",)
        assert (await gw.cancel_orders([])).canceled == ()
        assert (await gw.cancel_orders(["one"])).canceled == ("one",)
        assert (await gw.cancel_orders(["a", "b"])).canceled == ("a", "b")
        assert (await gw.cancel_orders([""])).canceled == ()
        assert await gw.send_order_heartbeat("") == "hb1"
        client.heartbeat_response = {"heartbeatId": "hb2"}
        assert await gw.send_order_heartbeat("hb1") == "hb2"
        client.heartbeat_response = {}
        with pytest.raises(GatewayError, match="missing heartbeat_id"):
            await gw.send_order_heartbeat("hb1")

    asyncio.run(run())


def test_aclose_behavior() -> None:
    async def run():
        client = FakeClobClient()
        http = PathHttp({})
        gw = ClobGateway(client, http=http)
        await gw.aclose()
        assert not http.closed and client.closed

        client2 = FakeClobClient()
        client2.close_async = True

        class BadClose:
            def close(self):
                raise RuntimeError("close failed")

        gw2 = ClobGateway(BadClose(), http=http)
        await gw2.aclose()

        gw3 = ClobGateway(client2)
        created_http = await gw3._http_client()
        assert gw3.http is created_http
        await gw3.aclose()
        assert gw3.http is None
        assert client2.closed

        class NoClose:
            pass

        await ClobGateway(NoClose(), http=http).aclose()

    asyncio.run(run())


def test_create_client(monkeypatch: pytest.MonkeyPatch) -> None:
    from turbo_edge_live import gateway as gw_module

    captured: dict[str, Any] = {}

    class DummyClient:
        @classmethod
        async def create(cls, **kwargs: Any):
            captured.update(kwargs)
            return "client"

    monkeypatch.setattr(gw_module, "AsyncSecureClient", DummyClient)
    settings = load_settings(
        env={
            "PRIVATE_KEY": "0x" + "22" * 32,
            "CLOB_API_KEY": "k",
            "CLOB_API_SECRET": "s",
            "CLOB_PASSPHRASE": "p",
            "POLYGON_RPC_URL": "https://rpc.invalid",
        }
    )
    result = asyncio.run(create_client(settings))
    assert result == "client"
    assert captured["private_key"] == "0x" + "22" * 32
    assert captured["credentials"].key == "k"
    assert captured["credentials"].secret == "s"
    assert captured["credentials"].passphrase == "p"
    assert captured["wallet"].startswith("0x")
