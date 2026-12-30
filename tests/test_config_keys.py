from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tests.conftest import TEST_PRIVATE_KEY, VALID_32
from turbo_edge_live.config import (
    DEFAULT_DB_PATH,
    ConfigError,
    load_settings,
    resolve_db_path,
)
from turbo_edge_live.keys import (
    CLOB_AUTH_MESSAGE,
    ApiKeyCredentials,
    KeyDerivationError,
    build_clob_auth_typed_data,
    build_l1_headers,
    derive_or_create_api_key,
    parse_api_key_payload,
    sign_clob_auth,
    wallet_address,
)
from turbo_edge_live.order_id import (
    OrderIdCandidates,
    OrderIdError,
    _bytes32,
    _encode_side,
    _strip_0x,
    compute_order_ids,
    domain_separator,
    order_contents_hash,
    order_digest,
)


class FakeResponse:
    def __init__(self, status: int, payload=None) -> None:
        self.status_code = status
        self._payload = payload

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeHttp:
    def __init__(self, responses: list[FakeResponse | Exception]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, str]] = []
        self.closed = False

    async def get(self, url: str, headers=None):
        self.calls.append(("GET", url))
        resp = self.responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        return resp

    async def post(self, url: str, headers=None):
        self.calls.append(("POST", url))
        resp = self.responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        return resp

    async def aclose(self) -> None:
        self.closed = True


def _payload(key: str = "key", secret: str = "secret", passphrase: str = "pass") -> dict:
    return {"apiKey": key, "secret": secret, "passphrase": passphrase}


def test_load_settings_full_and_secret_safe(tmp_path: Path) -> None:
    db_file = tmp_path / "custom.db"
    env = {
        "PRIVATE_KEY": TEST_PRIVATE_KEY,
        "CLOB_API_KEY": "api-key",
        "CLOB_API_SECRET": "api-secret-value",
        "CLOB_PASSPHRASE": "api-pass-value",
        "POLYGON_RPC_URL": "https://rpc.invalid/key",
        "TURBO_EDGE_LIVE_DB_PATH": str(db_file),
        "CLOB_URL": "https://clob.example/",
        "GAMMA_URL": "https://gamma.example",
        "BINANCE_REST_URL": "https://binance.example",
        "BINANCE_WS_URL": "wss://binance.example/ws",
        "CLOB_WS_URL": "wss://clob.example/ws",
        "MIN_LIQUID_USDC_MICRO": "42000000",
    }
    settings = load_settings(env=env)
    assert settings.db_path == db_file
    assert settings.clob_url == "https://clob.example/"
    assert settings.gamma_url == "https://gamma.example"
    assert settings.binance_rest_url == "https://binance.example"
    assert settings.binance_ws_url == "wss://binance.example/ws"
    assert settings.clob_ws_url == "wss://clob.example/ws"
    assert settings.min_liquid_usdc_micro == 42_000_000
    rendered = repr(settings) + str(settings)
    assert "api-secret-value" not in rendered
    assert TEST_PRIVATE_KEY not in rendered
    assert settings.require_private_key() == TEST_PRIVATE_KEY
    assert settings.require_rpc_url() == "https://rpc.invalid/key"
    assert settings.require_trading_credentials()[0] == TEST_PRIVATE_KEY


def test_load_settings_relative_db_and_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("PRIVATE_KEY", "CLOB_API_KEY", "CLOB_API_SECRET", "CLOB_PASSPHRASE", "POLYGON_RPC_URL", "TURBO_EDGE_LIVE_DB_PATH"):
        monkeypatch.delenv(key, raising=False)
    settings = load_settings(env={"TURBO_EDGE_LIVE_DB_PATH": "data/sub/live.db"}, require_credentials=False)
    assert settings.db_path.is_absolute()
    assert settings.db_path.name == "live.db"
    assert settings.private_key is None
    defaults = load_settings(env={}, require_credentials=False)
    assert defaults.db_path == DEFAULT_DB_PATH
    assert defaults.min_liquid_usdc_micro == 35_000_000
    resolved = resolve_db_path(env={"TURBO_EDGE_LIVE_DB_PATH": "data/other.db"})
    assert resolved.is_absolute()
    assert resolved.name == "other.db"
    assert resolved.parent.name == "data"


def test_load_settings_errors_and_validation() -> None:
    with pytest.raises(ConfigError, match="missing required"):
        load_settings(env={})
    with pytest.raises(ConfigError, match="PRIVATE_KEY"):
        load_settings(env={"PRIVATE_KEY": "not-a-key"}, require_credentials=False)
    with pytest.raises(ConfigError, match="integer"):
        load_settings(env={"MIN_LIQUID_USDC_MICRO": "abc"}, require_credentials=False)
    with pytest.raises(ConfigError, match="non-negative"):
        load_settings(env={"MIN_LIQUID_USDC_MICRO": "-1"}, require_credentials=False)
    partial = load_settings(env={"PRIVATE_KEY": " "}, require_credentials=False)
    assert partial.private_key is None
    with pytest.raises(ConfigError, match="PRIVATE_KEY is required"):
        partial.require_private_key()
    with pytest.raises(ConfigError, match="POLYGON_RPC_URL is required"):
        partial.require_rpc_url()


def test_load_settings_from_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"PRIVATE_KEY={TEST_PRIVATE_KEY}\n"
        "CLOB_API_KEY=filekey\n"
        "CLOB_API_SECRET=filesec\n"
        "CLOB_PASSPHRASE=filepass\n"
        "POLYGON_RPC_URL=https://file-rpc\n"
        "TURBO_EDGE_LIVE_DB_PATH=data/file.db\n"
    )
    monkeypatch.delenv("TURBO_EDGE_LIVE_DB_PATH", raising=False)
    settings = load_settings(env_file=env_file, require_credentials=False)
    assert settings.clob_api_key == "filekey"
    monkeypatch.setenv("TURBO_EDGE_LIVE_DB_PATH", str(tmp_path / "override.db"))
    overridden = load_settings(env_file=env_file, require_credentials=False)
    assert overridden.db_path == tmp_path / "override.db"
    missing = load_settings(env_file=tmp_path / "missing.env", require_credentials=False)
    assert missing.clob_api_key is None


def test_wallet_and_signing_helpers() -> None:
    address = wallet_address(TEST_PRIVATE_KEY)
    assert address.startswith("0x") and len(address) == 42
    assert wallet_address(TEST_PRIVATE_KEY[2:]) == address
    with pytest.raises(KeyDerivationError, match="invalid PRIVATE_KEY"):
        wallet_address("invalid")
    typed = build_clob_auth_typed_data(address, 123, nonce=2)
    assert typed["domain"]["name"] == "ClobAuthDomain"
    assert typed["message"]["message"] == CLOB_AUTH_MESSAGE
    assert typed["message"]["timestamp"] == "123"
    addr2, ts, sig = sign_clob_auth(TEST_PRIVATE_KEY, timestamp=123)
    assert addr2 == address and ts == 123
    assert sig.startswith("0x") and len(sig) == 132
    addr3, _, _ = sign_clob_auth(TEST_PRIVATE_KEY[2:], timestamp=124)
    assert addr3 == address
    with pytest.raises(KeyDerivationError):
        sign_clob_auth("badkey")
    headers = build_l1_headers(address, 123, sig, nonce=2)
    assert headers == {
        "POLY_ADDRESS": address,
        "POLY_SIGNATURE": sig,
        "POLY_TIMESTAMP": "123",
        "POLY_NONCE": "2",
    }


def test_api_key_credentials_and_payload_parsing() -> None:
    creds = ApiKeyCredentials(key="UNIQUEKEY123", secret="UNIQUESECRET456", passphrase="UNIQUEPASS789")
    assert "UNIQUEKEY123" not in repr(creds)
    assert "UNIQUESECRET456" not in repr(creds)
    assert "UNIQUEPASS789" not in repr(creds)
    assert creds.env_lines() == (
        "CLOB_API_KEY=UNIQUEKEY123",
        "CLOB_API_SECRET=UNIQUESECRET456",
        "CLOB_PASSPHRASE=UNIQUEPASS789",
    )
    assert parse_api_key_payload({"key": "k", "secret": "s", "passphrase": "p"}) == ApiKeyCredentials(
        key="k", secret="s", passphrase="p"
    )
    for payload in (
        None,
        [],
        {},
        {"apiKey": "k", "secret": "s"},
        {"apiKey": "", "secret": "s", "passphrase": "p"},
        {"apiKey": "k", "secret": "s", "passphrase": 3},
    ):
        with pytest.raises(KeyDerivationError):
            parse_api_key_payload(payload)


def test_derive_or_create_api_key_flows() -> None:
    async def run() -> None:
        http = FakeHttp([FakeResponse(200, _payload())])
        creds = await derive_or_create_api_key(
            TEST_PRIVATE_KEY, http=http, base_url="https://clob.example/", timestamp=100
        )
        assert creds.key == "key"
        assert [c[0] for c in http.calls] == ["GET"]
        assert http.calls[0][1] == "https://clob.example/auth/derive-api-key"

        http = FakeHttp([FakeResponse(404), FakeResponse(200, _payload("k2", "s2", "p2"))])
        creds = await derive_or_create_api_key(TEST_PRIVATE_KEY, http=http, timestamp=100)
        assert creds.key == "k2"
        assert [c[0] for c in http.calls] == ["GET", "POST"]

        http = FakeHttp([FakeResponse(200, _payload("forced"))])
        creds = await derive_or_create_api_key(
            TEST_PRIVATE_KEY, http=http, timestamp=100, force_create=True
        )
        assert creds.key == "forced"
        assert [c[0] for c in http.calls] == ["POST"]

        http = FakeHttp(
            [
                FakeResponse(404),
                FakeResponse(400),
                FakeResponse(200, _payload("derived")),
            ]
        )
        creds = await derive_or_create_api_key(TEST_PRIVATE_KEY, http=http, timestamp=100)
        assert creds.key == "derived"
        assert [c[0] for c in http.calls] == ["GET", "POST", "GET"]

        with pytest.raises(KeyDerivationError, match="HTTP 500"):
            await derive_or_create_api_key(
                TEST_PRIVATE_KEY, http=FakeHttp([FakeResponse(500)]), timestamp=100
            )
        with pytest.raises(KeyDerivationError, match="HTTP 401"):
            await derive_or_create_api_key(
                TEST_PRIVATE_KEY, http=FakeHttp([FakeResponse(401)]), timestamp=100
            )
        with pytest.raises(KeyDerivationError, match="create-api-key failed"):
            await derive_or_create_api_key(
                TEST_PRIVATE_KEY,
                http=FakeHttp([FakeResponse(403)]),
                timestamp=100,
                force_create=True,
            )
        with pytest.raises(KeyDerivationError, match="create-api-key failed"):
            await derive_or_create_api_key(
                TEST_PRIVATE_KEY,
                http=FakeHttp([FakeResponse(400)]),
                timestamp=100,
                force_create=True,
            )
        http = FakeHttp([FakeResponse(404), FakeResponse(400), FakeResponse(200, _payload("after400"))])
        creds = await derive_or_create_api_key(TEST_PRIVATE_KEY, http=http, timestamp=100)
        assert creds.key == "after400"
        with pytest.raises(KeyDerivationError, match="transport error"):
            await derive_or_create_api_key(
                TEST_PRIVATE_KEY,
                http=FakeHttp([httpx.ConnectError("down")]),
                timestamp=100,
            )
        with pytest.raises(KeyDerivationError, match="CLOB auth failed"):
            await derive_or_create_api_key(
                TEST_PRIVATE_KEY,
                http=FakeHttp([FakeResponse(200, ValueError("bad json"))]),
                timestamp=100,
            )
        with pytest.raises(KeyDerivationError, match="derive-api-key failed with HTTP 404"):
            await derive_or_create_api_key(
                TEST_PRIVATE_KEY,
                http=FakeHttp([FakeResponse(400), FakeResponse(400), FakeResponse(404)]),
                timestamp=100,
            )

    asyncio.run(run())


def test_order_id_computation_and_validation() -> None:
    signed = SimpleNamespace(
        salt=1,
        maker="0x0000000000000000000000000000000000000001",
        signer="0x0000000000000000000000000000000000000001",
        token_id=123,
        maker_amount=2_250_000,
        taker_amount=5_000_000,
        side="BUY",
        signature_type=0,
        timestamp=1700000000000,
        metadata="0x" + "00" * 32,
        builder=VALID_32,
    )
    sep = domain_separator("0xE111180000d2663C0091e4f400237545B87B996B")
    assert len(sep) == 32
    contents = order_contents_hash(signed)
    digest = order_digest(signed, "0xE111180000d2663C0091e4f400237545B87B996B")
    assert contents.startswith("0x") and len(contents) == 66
    assert digest.startswith("0x") and len(digest) == 66
    ids = compute_order_ids(signed, "0xe111180000d2663c0091e4f400237545b87b996b")
    assert isinstance(ids, OrderIdCandidates)
    assert ids.primary == digest
    assert ids.candidates == (digest, contents)
    same = OrderIdCandidates(digest=digest, contents_hash=digest)
    assert same.candidates == (digest,)
    assert _strip_0x("0XAB") == "AB"
    assert _strip_0x("AB") == "AB"
    assert _encode_side("BUY") == 0
    assert _encode_side("SELL") == 1
    with pytest.raises(OrderIdError):
        _encode_side("HOLD")
    assert _bytes32("0x00", "field") == b"\x00" * 32
    with pytest.raises(OrderIdError):
        _bytes32("0x" + "00" * 33, "field")
    bad = SimpleNamespace(**{**signed.__dict__, "side": "SHORT"})
    with pytest.raises(OrderIdError):
        order_contents_hash(bad)
