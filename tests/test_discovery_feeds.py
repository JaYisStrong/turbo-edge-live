from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from typing import Any

import pytest

from tests.conftest import gamma_event_dict, make_window
from turbo_edge_live import feeds_binance as fb
from turbo_edge_live.discovery import (
    AsyncGammaClient,
    DiscoveryError,
    GammaEvent,
    MalformedOutcomePrices,
    align_window_start,
    desired_windows,
    parse_gamma_event,
    parse_outcome_prices,
    parse_outcome_prices_side,
    slug_for,
    window_bounds,
    window_from_gamma,
    window_id_for,
)
from turbo_edge_live.domain import Side
from turbo_edge_live.feeds_binance import (
    BinanceEvent,
    BinanceFeed,
    fetch_open_price,
    klines_url,
    parse_binance_message,
    parse_klines_rest,
    seed_klines,
    stream_names,
    subscription_message,
)
from turbo_edge_live.feeds_polymarket import (
    PmEvent,
    PolymarketFeed,
    build_subscription,
    is_feed_silent,
    parse_levels,
    parse_polymarket_message,
)


def test_discovery_window_helpers() -> None:
    assert align_window_start(0) == 0
    assert align_window_start(899) == 0
    assert align_window_start(900) == 900
    assert window_bounds(1799) == (900, 1800)
    assert slug_for("DOGE", 1800) == "doge-updown-15m-1800"
    assert window_id_for("SOL", 1800) == "sol-updown-15m-1800"
    # prefetch starts only at 60s before next window
    assert desired_windows(839) == [(0, 839)]
    assert desired_windows(840) == [(0, 840), (900, 840)]
    assert desired_windows(899) == [(0, 899), (900, 840)]
    assert desired_windows(900) == [(900, 900)]
    assert desired_windows(1740) == [(900, 1740), (1800, 1740)]


def test_parse_gamma_event_and_window() -> None:
    raw = gamma_event_dict("DOGE", 1000)
    event = parse_gamma_event(raw, "DOGE", 1000)
    assert event.slug == "doge-updown-15m-1000"
    assert event.title == raw["title"]
    assert event.up_token_id == "DOGE-UP-TOKEN"
    assert event.down_token_id == "DOGE-DOWN-TOKEN"
    assert event.condition_id == "0x" + "cd" * 32
    # list fields + numeric token id + missing slug/title + condition_id alias
    variant = {
        "markets": [
            {
                "clobTokenIds": [123, "456"],
                "outcomes": [" Up ", "DOWN"],
                "condition_id": "cond2",
            }
        ]
    }
    parsed = parse_gamma_event(variant, "SOL", 2000)
    assert isinstance(parsed, GammaEvent)
    assert parsed.up_token_id == "123" and parsed.down_token_id == "456"
    assert parsed.title == "sol-updown-15m-2000"
    assert parsed.condition_id == "cond2"
    # missing condition id -> empty
    no_cond = gamma_event_dict("DOGE", 1000)
    no_cond["markets"][0].pop("conditionId")
    assert parse_gamma_event(no_cond, "DOGE", 1000).condition_id == ""
    # non-string condition -> empty
    no_cond["markets"][0]["condition_id"] = 123
    assert parse_gamma_event(no_cond, "DOGE", 1000).condition_id == ""
    # missing slug accepted
    no_slug = gamma_event_dict("DOGE", 1000)
    no_slug.pop("slug")
    assert parse_gamma_event(no_slug, "DOGE", 1000).slug == "doge-updown-15m-1000"
    # window_from_gamma
    window = window_from_gamma(raw, "DOGE", 1000, 123456)
    assert window.window_id == "doge-updown-15m-1000"
    assert window.t_start == 1000 and window.t_end == 1900
    assert window.up_token_id == "DOGE-UP-TOKEN"
    assert window.condition_id == "0x" + "cd" * 32
    assert window.created_ts == 123456 and window.updated_ts == 123456


@pytest.mark.parametrize(
    ("event", "pattern"),
    [
        ([], "must be a JSON object"),
        ({}, "no markets"),
        ({"markets": []}, "no markets"),
        ({"markets": ["x"]}, "malformed"),
        ({"markets": [{"clobTokenIds": True, "outcomes": ["Up", "Down"]}]}, "not a JSON list/string"),
        ({"markets": [{"clobTokenIds": "{bad", "outcomes": ["Up", "Down"]}]}, "not valid JSON"),
        ({"markets": [{"clobTokenIds": "{}", "outcomes": ["Up", "Down"]}]}, "must be a list"),
        ({"markets": [{"clobTokenIds": ["a"], "outcomes": ["Up", "Down"]}]}, "length mismatch"),
        ({"markets": [{"clobTokenIds": ["a", 2], "outcomes": [1, "Down"]}]}, "entry malformed"),
        ({"markets": [{"clobTokenIds": ["a", "b", "c"], "outcomes": ["Up", "Up", "Down"]}]}, "duplicate"),
        ({"markets": [{"clobTokenIds": ["a", "b"], "outcomes": ["Yes", "No"]}]}, "lacks Up/Down"),
        ({"slug": "wrong", "markets": [{"clobTokenIds": ["a", "b"], "outcomes": ["Up", "Down"]}]}, "slug mismatch"),
    ],
)
def test_parse_gamma_event_errors(event: Any, pattern: str) -> None:
    with pytest.raises(DiscoveryError, match=pattern):
        parse_gamma_event(event, "DOGE", 1000)


def test_parse_outcome_prices_all_outcomes() -> None:
    assert parse_outcome_prices(["1", "0"]) is Side.UP
    assert parse_outcome_prices(["0.0", "1"]) is Side.DOWN
    assert parse_outcome_prices('["0.99", "0.01"]') is Side.UP
    assert parse_outcome_prices([Decimal("0.01"), Decimal("0.99")]) is Side.DOWN
    assert parse_outcome_prices_side(["0.5", "0.5"]) is None
    assert parse_outcome_prices([0.9, 0.05]) is None
    assert parse_outcome_prices([1, 0]) is Side.UP


@pytest.mark.parametrize(
    ("prices", "pattern"),
    [
        (None, "missing"),
        ([], "must have 2"),
        (["1"], "must have 2"),
        (["1", "0", "0"], "must have 2"),
        ([True, "0"], "not numeric"),
        (["abc", "1"], "not numeric"),
        (["NaN", "1"], "out of range"),
        (["Infinity", "0"], "out of range"),
        (["-0.1", "1"], "out of range"),
        (["1.1", "0"], "out of range"),
        (["0.2", "0.2"], "sum far from 1"),
        (123, "not a JSON list/string"),
        ("{bad", "not valid JSON"),
        ("{}", "must be a list"),
    ],
)
def test_parse_outcome_prices_malformed(prices: Any, pattern: str) -> None:
    with pytest.raises(MalformedOutcomePrices, match=pattern):
        parse_outcome_prices(prices)


class GammaResponse:
    def __init__(self, status: int = 200, payload: Any = None, json_error: Exception | None = None):
        self.status_code = status
        self.payload = payload
        self.json_error = json_error

    def json(self):
        if self.json_error is not None:
            raise self.json_error
        return self.payload


class GammaHttp:
    def __init__(self, responses: list[Any]):
        self.responses = responses
        self.calls: list[str] = []
        self.closed = False

    async def get(self, url: str):
        self.calls.append(url)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def aclose(self) -> None:
        self.closed = True


def test_async_gamma_client_retries_and_errors() -> None:
    async def run() -> None:
        raw = gamma_event_dict("DOGE", 1000)
        sleeps: list[float] = []

        def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        http = GammaHttp(
            [
                RuntimeError("net"),
                GammaResponse(429),
                GammaResponse(502),
                GammaResponse(200, raw),
            ]
        )
        client = AsyncGammaClient(http=http, max_attempts=4, sleep=fake_sleep)
        result = await client.fetch_event("DOGE", 1000)
        assert result == raw
        assert sleeps == [1.0, 2.0, 4.0]
        assert len(http.calls) == 4
        assert http.calls[0] == "https://gamma-api.polymarket.com/events/slug/doge-updown-15m-1000"
        assert not http.closed
        await client.aclose()
        assert not http.closed  # externally owned client not closed

        # unsupported asset fails before HTTP
        with pytest.raises(DiscoveryError, match="unsupported asset"):
            await client.fetch_event("BTC", 1000)

        # 404 exhausts retries
        http2 = GammaHttp([GammaResponse(404), GammaResponse(404)])
        client2 = AsyncGammaClient(http=http2, max_attempts=2, sleep=fake_sleep)
        with pytest.raises(DiscoveryError, match="404"):
            await client2.fetch_event("DOGE", 1000)
        assert len(http2.calls) == 2

        # non-transient 400 fails immediately
        http3 = GammaHttp([GammaResponse(400)])
        client3 = AsyncGammaClient(http=http3, max_attempts=4, sleep=fake_sleep)
        with pytest.raises(DiscoveryError, match="HTTP 400"):
            await client3.fetch_event("DOGE", 1000)
        assert len(http3.calls) == 1

        # invalid JSON fails immediately
        http4 = GammaHttp([GammaResponse(200, json_error=ValueError("bad json"))])
        client4 = AsyncGammaClient(http=http4, max_attempts=4, sleep=fake_sleep)
        with pytest.raises(DiscoveryError, match="invalid JSON"):
            await client4.fetch_event("DOGE", 1000)
        assert len(http4.calls) == 1

        # non-object payload
        http5 = GammaHttp([GammaResponse(200, [])])
        client5 = AsyncGammaClient(http=http5, max_attempts=1)
        with pytest.raises(DiscoveryError, match="not an object"):
            await client5.fetch_event("DOGE", 1000)

        # async sleep callable branch
        async def async_sleep(delay: float) -> None:
            sleeps.append(delay)

        http6 = GammaHttp([GammaResponse(500), GammaResponse(200, raw)])
        client6 = AsyncGammaClient(http=http6, max_attempts=2, sleep=async_sleep)
        assert await client6.fetch_event("DOGE", 1000) == raw

        # discover + fetch_outcome
        unresolved = gamma_event_dict("DOGE", 1000)
        unresolved["markets"][0]["outcomePrices"] = ["0.5", "0.5"]
        http7 = GammaHttp([GammaResponse(200, raw), GammaResponse(200, unresolved)])
        client7 = AsyncGammaClient(http=http7, max_attempts=1, sleep=fake_sleep)
        window = await client7.discover("DOGE", 1000, 555)
        assert window.window_id == "doge-updown-15m-1000"
        assert await client7.fetch_outcome("DOGE", 1000) is None

        resolved = gamma_event_dict("DOGE", 1000)
        resolved["markets"][0]["outcomePrices"] = ["1", "0"]
        http8 = GammaHttp([GammaResponse(200, resolved)])
        client8 = AsyncGammaClient(http=http8, max_attempts=1, sleep=fake_sleep)
        assert await client8.fetch_outcome("DOGE", 1000) is Side.UP

        # fetch_outcome malformed event shapes
        for payload, pattern in [
            ({"markets": []}, "no markets"),
            ({"markets": ["bad"]}, "malformed"),
        ]:
            http_bad = GammaHttp([GammaResponse(200, payload)])
            client_bad = AsyncGammaClient(http=http_bad, max_attempts=1, sleep=fake_sleep)
            with pytest.raises(MalformedOutcomePrices, match=pattern):
                await client_bad.fetch_outcome("DOGE", 1000)

        # owns http: _client creates and aclose closes
        from turbo_edge_live import discovery as discovery_module

        created: list[GammaHttp] = []

        def make_client(*args: Any, **kwargs: Any):
            client = GammaHttp([GammaResponse(200, raw)])
            created.append(client)
            return client

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(discovery_module.httpx, "AsyncClient", make_client)
        try:
            owned = AsyncGammaClient(max_attempts=1)
            assert await owned.fetch_event("DOGE", 1000) == raw
            assert created[0].closed is False
            await owned.aclose()
            assert created[0].closed is True
            assert owned.http is None
            await owned.aclose()
        finally:
            monkeypatch.undo()

    asyncio.run(run())


def test_binance_subscription_and_parsing() -> None:
    names = stream_names()
    assert "dogeusdt@bookTicker" in names and "solusdt@kline_1m" in names
    assert len(names) == 6
    assert stream_names({"A": "ABCUSDT"}) == ["abcusdt@bookTicker", "abcusdt@kline_1m"]
    msg = json.loads(subscription_message(["x"], request_id=9))
    assert msg == {"method": "SUBSCRIBE", "params": ["x"], "id": 9}
    default_msg = json.loads(subscription_message())
    assert default_msg["params"] == names

    raw = {
        "stream": "dogeusdt@bookTicker",
        "data": {"e": "bookTicker", "E": 1234, "s": "DOGEUSDT", "b": "0.101", "a": "0.102"},
    }
    ev = parse_binance_message(json.dumps(raw), 9999)
    assert ev == BinanceEvent(
        kind="spot", asset="DOGE", ts_ms=1234, bid=Decimal("0.101"), ask=Decimal("0.102")
    )
    # unwrapped dict, bytes, E fallback
    ev2 = parse_binance_message(
        json.dumps({"s": "xrpusdt", "b": "1", "a": "1.1"}).encode(), 5555
    )
    assert ev2 is not None and ev2.asset == "XRP" and ev2.ts_ms == 5555
    ev3 = parse_binance_message({"s": "solusdt", "b": "2", "a": "3", "E": 77}, 1)
    assert ev3 is not None and ev3.ts_ms == 77

    # spot invalid cases
    for bad in (
        "not json",
        b"\xff\xfe",
        [],
        {},
        {"s": "UNKNOWN", "b": "1", "a": "2"},
        {"s": "DOGEUSDT"},
        {"s": "DOGEUSDT", "b": "bad", "a": "1"},
        {"s": "DOGEUSDT", "b": "0", "a": "1"},
        {"s": "DOGEUSDT", "b": "2", "a": "1"},
        {"e": "aggTrade", "s": "DOGEUSDT"},
    ):
        assert parse_binance_message(bad, 1) is None

    kline_data = {
        "e": "kline",
        "E": 2000,
        "s": "DOGEUSDT",
        "k": {
            "t": 60_000,
            "i": "1m",
            "o": "0.10",
            "c": "0.11",
            "x": True,
        },
    }
    k = parse_binance_message({"data": kline_data}, 1)
    assert k == BinanceEvent(
        kind="kline",
        asset="DOGE",
        ts_ms=2000,
        open_time_sec=60,
        open_price=Decimal("0.10"),
        close_price=Decimal("0.11"),
    )
    # kline variations
    assert parse_binance_message({**kline_data, "k": {"x": True, "t": 1, "o": 1, "c": 2}}, 1) is not None
    for bad_k in (
        {**kline_data, "k": "no"},
        {**kline_data, "k": {**kline_data["k"], "x": False}},
        {**kline_data, "k": {**kline_data["k"], "i": "5m"}},
        {**kline_data, "k": {"t": 1, "o": "bad", "c": "2", "x": True}},
        {**kline_data, "k": {"o": "1", "c": "2", "x": True}},
    ):
        assert parse_binance_message(bad_k, 1) is None


def test_binance_rest_helpers_and_open_price() -> None:
    rows = [
        [0, "1", "2", "3", "4", "5", 59_999],
        [60_000, "4", "5", "6", "8", "9", 119_999],
        [120_000, "9", "9", "9", "9", "9", 179_999],
    ]
    parsed = parse_klines_rest(rows, "DOGE", 120_000)
    assert parsed == [
        (0, Decimal("1"), Decimal("4")),
        (60, Decimal("4"), Decimal("8")),
    ]
    # future candle excluded, malformed rows ignored, limit enforced
    assert parse_klines_rest(rows, "DOGE", 59_999) == [(0, Decimal("1"), Decimal("4"))]
    assert parse_klines_rest("bad", "DOGE", 1) == []
    bad_rows = [
        None,
        [1, 2],
        ["bad", "1", "1", "1", "1", "1", "1"],
        [1, "bad", "1", "1", "1", "1", "1"],
        [1, "1", "1", "1", "1", "1", "bad"],
    ]
    assert parse_klines_rest(bad_rows, "DOGE", 999999) == []
    many = [[i * 1000, "1", "1", "1", "1", "1", i * 1000 + 999] for i in range(130)]
    limited = parse_klines_rest(many, "DOGE", 999999)
    assert len(limited) == 120
    assert limited[0][0] == 10 and limited[-1][0] == 129
    assert klines_url("DOGE", "https://rest.example/") == (
        "https://rest.example/api/v3/klines?symbol=DOGEUSDT&interval=1m&limit=120"
    )

    class Resp:
        def __init__(self, status: int = 200, payload: Any = None, error: Exception | None = None):
            self.status_code = status
            self.payload = payload
            self.error = error

        def json(self):
            if self.error:
                raise self.error
            return self.payload

    class Http:
        def __init__(self, resp: Any = None, error: Exception | None = None):
            self.resp = resp
            self.error = error
            self.calls: list[str] = []
            self.closed = False

        async def get(self, url: str, params: dict[str, str] | None = None):
            self.calls.append(url)
            if self.error:
                raise self.error
            return self.resp

        async def aclose(self) -> None:
            self.closed = True

    async def run() -> None:
        assert await fetch_open_price("BTC", 1000, http=Http()) is None
        ok = Http(Resp(200, [[1000_000, "0.55", "0", "0", "0", "0", "x"]]))
        assert await fetch_open_price("DOGE", 1000, http=ok) == Decimal("0.55")
        assert "startTime=1000000" in ok.calls[0]
        assert await fetch_open_price("DOGE", 1000, http=Http(Resp(500))) is None
        assert await fetch_open_price("DOGE", 1000, http=Http(Resp(200, {"a": 1}))) is None
        assert await fetch_open_price("DOGE", 1000, http=Http(Resp(200, []))) is None
        assert await fetch_open_price("DOGE", 1000, http=Http(Resp(200, [{}]))) is None
        assert await fetch_open_price("DOGE", 1000, http=Http(Resp(200, [[999, "1"]]))) is None
        assert await fetch_open_price("DOGE", 1000, http=Http(Resp(200, [[1000_000, "0"]]))) is None
        assert await fetch_open_price("DOGE", 1000, http=Http(Resp(200, [[1000_000, "bad"]]))) is None
        assert await fetch_open_price("DOGE", 1000, http=Http(error=RuntimeError("down"))) is None
        assert await fetch_open_price("DOGE", 1000, http=Http(Resp(error=ValueError("json")))) is None

        # owned client path
        created: list[Http] = []

        def make_client(*args: Any, **kwargs: Any):
            c = Http(Resp(200, [[1000_000, "0.55"]]))
            created.append(c)
            return c

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(fb.httpx, "AsyncClient", make_client)
        try:
            assert await fetch_open_price("DOGE", 1000) == Decimal("0.55")
            assert created[0].closed is True
        finally:
            monkeypatch.undo()

        # seed_klines across all symbols with mixed results
        class SeedHttp:
            def __init__(self):
                self.calls = 0

            async def get(self, url: str):
                self.calls += 1
                if "DOGEUSDT" in url:
                    return Resp(200, [[0, "1", "1", "1", "2", "1", 500]])
                if "XRPUSDT" in url:
                    return Resp(503)
                raise RuntimeError("net")

        seeded = await seed_klines(SeedHttp(), 1000)
        assert set(seeded) == {"DOGE", "XRP", "SOL"}
        assert seeded["DOGE"] == [(0, Decimal("1"), Decimal("2"))]
        assert seeded["XRP"] == [] and seeded["SOL"] == []

        # BinanceFeed and PolymarketFeed callbacks
        events: list[tuple] = []
        feed = BinanceFeed(
            lambda *a: events.append(("spot", *a)),
            lambda *a: events.append(("kline", *a)),
        )
        assert feed.ws_url.startswith("wss://")
        feed.on_spot("DOGE", 1, Decimal("1"), Decimal("2"))
        assert events[0][0] == "spot"

        recent: list[tuple] = []
        pm = PolymarketFeed(
            lambda: ["t1", "t2"],
            on_book=lambda *a: recent.append(("book", *a)),
            on_price_change=lambda *a: recent.append(("pc", *a)),
            on_tick_size_change=lambda *a: recent.append(("tick", *a)),
        )
        seed_http = Http(
            Resp(
                200,
                {
                    "bids": [{"price": "0.40", "size": "5"}],
                    "asks": [{"price": "0.60", "size": "5"}],
                },
            )
        )
        pm.rest_url = "https://clob.example"
        await pm._seed_books(seed_http, 123)
        # fake Http returns same response for each token
        assert len([r for r in recent if r[0] == "book"]) == 2
        assert recent[0][1] == "t1"
        assert recent[0][2] == [(Decimal("0.40"), 5)]
        # empty provider skips calls
        pm2 = PolymarketFeed(
            lambda: [],
            on_book=lambda *a: None,
            on_price_change=lambda *a: None,
        )
        await pm2._seed_books(Http(), 1)

        # _seed_books failures per token are swallowed
        recent.clear()
        pm3 = PolymarketFeed(
            lambda: ["a", "b", "c", "d"],
            on_book=lambda *a: recent.append(a),
            on_price_change=lambda *a: None,
        )

        class MixedSeed:
            def __init__(self):
                self.i = 0

            async def get(self, url: str, params: dict[str, str]):
                self.i += 1
                if self.i == 1:
                    return Resp(500)
                if self.i == 2:
                    return Resp(200, [])
                if self.i == 3:
                    raise RuntimeError("down")
                return Resp(200, {"bids": [], "asks": []})

        await pm3._seed_books(MixedSeed(), 1)
        assert len(recent) == 1 and recent[0][0] == "d"

    asyncio.run(run())


def test_polymarket_parsing() -> None:
    sub = json.loads(build_subscription(["a", "b"], initial_dump=False))
    assert sub == {"assets_ids": ["a", "b"], "type": "market", "initial_dump": False}
    assert parse_levels("not a list") == ()
    assert parse_levels(
        [
            {"price": "0.5", "size": "10"},
            {"price": "0.4", "size": "2.9"},
            {"price": "0.3", "size": "0"},
            {"price": "0", "size": "5"},
            {"price": "-0.1", "size": "5"},
            {"price": "0.6", "size": "-1"},
            {"price": "bad", "size": "1"},
            {"price": "0.7", "size": "bad"},
            {"size": "1"},
            "junk",
            {"price": "0.8", "size": "3"},
        ]
    ) == ((Decimal("0.5"), 10), (Decimal("0.4"), 2), (Decimal("0.8"), 3))
    assert parse_polymarket_message("   ") == []
    assert parse_polymarket_message("pong") == [PmEvent(kind="pong")]
    assert parse_polymarket_message("PONG") == [PmEvent(kind="pong")]
    assert parse_polymarket_message(b"\xff") == []
    assert parse_polymarket_message("{bad") == []
    assert parse_polymarket_message(b"[]") == []
    assert parse_polymarket_message('["not-dict"]') == []

    book = parse_polymarket_message(
        json.dumps(
            {
                "event_type": "book",
                "asset_id": "t1",
                "bids": [{"price": "0.4", "size": "5"}],
                "asks": [{"price": "0.6", "size": "4"}],
            }
        )
    )
    def pj(value: Any):
        return parse_polymarket_message(json.dumps(value))

    assert len(book) == 1 and book[0].kind == "book"
    assert book[0].token_id == "t1" and book[0].bids == ((Decimal("0.4"), 5),)
    assert pj({"type": "book", "token_id": "t2", "b": [], "a": []})[0].token_id == "t2"
    assert pj({"event_type": "book"}) == []
    assert pj({"event_type": "book", "asset_id": ""}) == []
    # multiple events in list, unknown ignored
    multi = parse_polymarket_message(
        json.dumps(
            [
                {"event_type": "unknown"},
                {"event_type": "book", "asset_id": "t", "bids": [], "asks": []},
            ]
        )
    )
    assert [e.kind for e in multi] == ["book"]

    changes = pj(
        {
            "event_type": "price_change",
            "asset_id": "top",
            "price_changes": [
                {"asset_id": "a", "price": "0.4", "size": "5", "side": "BUY"},
                {"token_id": "b", "price": "0.6", "size": "0", "side": "sell"},
                {"price": "0.5", "size": "1", "side": "BUY"},
                {"price": "0", "size": "1", "side": "BUY"},
                {"price": "0.5", "size": "-1", "side": "BUY"},
                {"price": "bad", "size": "1", "side": "BUY"},
                {"price": "0.5", "size": "1", "side": "HOLD"},
                "junk",
            ],
        }
    )
    assert [(e.token_id, e.book_side, e.price, e.size) for e in changes] == [
        ("a", "bid", Decimal("0.4"), 5),
        ("b", "ask", Decimal("0.6"), 0),
        ("top", "bid", Decimal("0.5"), 1),
    ]
    assert pj({"event_type": "price_change", "changes": "bad"}) == []
    assert pj({"event_type": "price_change", "changes": None}) == []
    assert pj(
        {
            "event_type": "price_change",
            "changes": [{"token_id": "", "price": "0.5", "size": "1", "side": "BUY"}],
        }
    ) == []
    assert pj(
        {"event_type": "price_change", "changes": [{"asset_id": "a", "price": "1", "size": "1", "side": "HOLD"}]}
    ) == []
    # invalid numeric entries skipped
    assert pj(
        {"event_type": "price_change", "changes": [{"asset_id": "a", "price": "bad", "size": "1", "side": "BUY"}]}
    ) == []

    trades = pj(
        {
            "event_type": "last_trade_price",
            "asset_id": "t",
            "price": "0.5",
            "size": "3",
            "side": "BUY",
        }
    )
    assert trades[0].kind == "last_trade_price" and trades[0].book_side == "BUY"
    trade2 = pj(
        {"event_type": "last_trade_price", "token_id": "t2", "price": "0.4", "size": "-2"}
    )[0]
    assert trade2.book_side is None and trade2.size == 0
    for bad in (
        {"event_type": "last_trade_price"},
        {"event_type": "last_trade_price", "asset_id": "t", "price": "0"},
        {"event_type": "last_trade_price", "asset_id": "t", "price": "0.5", "size": "bad"},
        {"event_type": "last_trade_price", "asset_id": "t", "price": "bad"},
    ):
        assert pj(bad) == []

    ticks = pj(
        {"event_type": "tick_size_change", "asset_id": "t", "new_tick_size": "0.001"}
    )
    assert ticks[0] == PmEvent(kind="tick_size_change", token_id="t", tick_size=Decimal("0.001"))
    assert pj(
        {"event_type": "tick_size_change", "token_id": "t", "tick_size": "0.01"}
    )[0].tick_size == Decimal("0.01")
    for bad in (
        {"event_type": "tick_size_change"},
        {"event_type": "tick_size_change", "asset_id": "t", "new_tick_size": "bad"},
        {"event_type": "tick_size_change", "asset_id": "t", "new_tick_size": "0"},
        {"event_type": "tick_size_change", "asset_id": "t"},
    ):
        assert pj(bad) == []

    assert not is_feed_silent(10.0, 35.0, threshold=25.0)
    assert is_feed_silent(10.0, 35.1, threshold=25.0)
    assert isinstance(make_window("DOGE", 1000).window_id, str)
