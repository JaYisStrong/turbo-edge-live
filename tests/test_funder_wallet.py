from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.conftest import TEST_PRIVATE_KEY

FUNDER = "0x1111111111111111111111111111111111111111"
SIGNER = "0x0000000000000000000000000000000000000001"


# --------------------------------------------------------------------- config


def _env_with_funder(**overrides: Any) -> dict[str, str]:
    env = {
        "PRIVATE_KEY": TEST_PRIVATE_KEY,
        "CLOB_API_KEY": "k",
        "CLOB_API_SECRET": "s",
        "CLOB_PASSPHRASE": "p",
        "POLYGON_RPC_URL": "https://rpc.invalid",
        "FUNDER_ADDRESS": FUNDER,
    }
    env.update({k: str(v) for k, v in overrides.items()})
    return env


def test_config_funder_and_signature_type_defaults_and_fallbacks() -> None:
    from turbo_edge_live.config import ConfigError, load_settings

    settings = load_settings(env=_env_with_funder(SIGNATURE_TYPE="1"))
    assert settings.funder_address == FUNDER
    assert settings.signature_type == 1
    assert settings.require_funder_address() == FUNDER
    assert settings.uses_funder_wallet is True

    defaulted = load_settings(env=_env_with_funder(), require_credentials=False)
    assert defaulted.signature_type == 3

    for sig, expected in [("0", 0), ("1", 1), ("2", 2), ("3", 3)]:
        loaded = load_settings(env=_env_with_funder(SIGNATURE_TYPE=sig))
        assert loaded.signature_type == expected

    # Funder fallback to signer EOA when FUNDER_ADDRESS is not set.
    no_funder = load_settings(
        env=_env_with_funder(FUNDER_ADDRESS="", SIGNATURE_TYPE="0")
    )
    assert no_funder.funder_address is None
    resolved = no_funder.require_funder_address()
    assert resolved.startswith("0x") and len(resolved) == 42

    # Missing both funder and private key errors.
    empty = load_settings(env={}, require_credentials=False)
    with pytest.raises(ConfigError, match="FUNDER_ADDRESS is required"):
        empty.require_funder_address()

    # Address without 0x is normalized.
    normalized = load_settings(env=_env_with_funder(FUNDER_ADDRESS="ab" * 20))
    assert normalized.funder_address == "0x" + "ab" * 20

    with pytest.raises(ConfigError, match="FUNDER_ADDRESS"):
        load_settings(env=_env_with_funder(FUNDER_ADDRESS="not-an-address"))
    for bad in ["abc", "4", "-1", "99"]:
        with pytest.raises(ConfigError, match="SIGNATURE_TYPE"):
            load_settings(env=_env_with_funder(SIGNATURE_TYPE=bad))


def test_config_reads_funder_and_signature_from_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from turbo_edge_live.config import load_settings

    for key in ("FUNDER_ADDRESS", "SIGNATURE_TYPE"):
        monkeypatch.delenv(key, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"PRIVATE_KEY={TEST_PRIVATE_KEY}\n"
        f"FUNDER_ADDRESS={FUNDER}\n"
        "SIGNATURE_TYPE=2\n",
        encoding="utf-8",
    )
    settings = load_settings(env_file=env_file, require_credentials=False)
    assert settings.funder_address == FUNDER
    assert settings.signature_type == 2

    monkeypatch.setenv("FUNDER_ADDRESS", FUNDER)
    monkeypatch.setenv("SIGNATURE_TYPE", "0")
    overridden = load_settings(env_file=env_file, require_credentials=False)
    assert overridden.signature_type == 0


def test_env_example_documents_funder_and_signature_type() -> None:
    text = Path(".env.example").read_text()
    assert "FUNDER_ADDRESS=" in text
    assert "SIGNATURE_TYPE=3" in text


# -------------------------------------------------------------------- gateway


def test_create_client_passes_funder_and_signature_type(monkeypatch: pytest.MonkeyPatch) -> None:
    from turbo_edge_live import gateway as gw

    captured: dict[str, Any] = {}

    class DummyClient:
        @classmethod
        async def create(cls, **kwargs: Any) -> str:
            captured.update(kwargs)
            return "client"

    monkeypatch.setattr(gw, "AsyncSecureClient", DummyClient)
    settings = gw.Settings(
        private_key=TEST_PRIVATE_KEY,
        clob_api_key="k",
        clob_api_secret="s",
        clob_passphrase="p",
        polygon_rpc_url="https://rpc.invalid",
        funder_address=FUNDER,
        signature_type=3,
    )
    assert asyncio.run(gw.create_client(settings)) == "client"
    assert captured["private_key"] == TEST_PRIVATE_KEY
    assert captured["wallet"] == FUNDER
    assert captured["funder"] == FUNDER
    assert captured["signature_type"] == 3


def test_client_create_kwargs_adapts_to_explicit_sdk_signatures() -> None:
    from turbo_edge_live.gateway import _client_create_kwargs

    creds = SimpleNamespace(key="k")

    async def explicit_wallet(*, private_key: str, wallet: str, credentials: Any) -> None:
        return None

    kwargs = _client_create_kwargs(
        private_key="pk",
        funder=FUNDER,
        signature_type=2,
        credentials=creds,
        create_fn=explicit_wallet,
    )
    assert kwargs == {"private_key": "pk", "wallet": FUNDER, "credentials": creds}

    async def explicit_funder(
        *, private_key: str, funder: str, signature_type: int, credentials: Any
    ) -> None:
        return None

    kwargs2 = _client_create_kwargs(
        private_key="pk",
        funder=FUNDER,
        signature_type=1,
        credentials=creds,
        create_fn=explicit_funder,
    )
    assert kwargs2 == {
        "private_key": "pk",
        "funder": FUNDER,
        "signature_type": 1,
        "credentials": creds,
    }


def test_balance_allowance_falls_back_to_onchain_when_clob_returns_zero() -> None:
    from turbo_edge_live.gateway import ClobGateway

    class Client:
        def __init__(self) -> None:
            self.response: Any = {"balance": 0, "allowances": {}}

        async def get_balance_allowance(self, **kwargs: Any) -> Any:
            return self.response

    calls: list[str] = []

    async def provider() -> int:
        calls.append("onchain")
        return 40_080_000

    gw = ClobGateway(
        Client(),
        owner_address=SIGNER,
        funder_address=FUNDER,
        signature_type=3,
        onchain_balance_provider=provider,
    )
    view = asyncio.run(gw.get_balance_allowance())
    assert view.balance_micro == 40_080_000
    assert calls == ["onchain"]

    # Non-zero CLOB balance does not call fallback.
    client = Client()
    client.response = {"balance": 12_000_000, "allowances": {FUNDER: 99}}
    gw2 = ClobGateway(client, funder_address=FUNDER, onchain_balance_provider=provider)
    view2 = asyncio.run(gw2.get_balance_allowance())
    assert view2.balance_micro == 12_000_000
    assert view2.allowance_for(FUNDER) == 99
    assert calls == ["onchain"]

    # Provider failure returns 0 cleanly rather than raising.
    def broken() -> int:
        raise RuntimeError("rpc down")

    client.response = {"balance": 0, "allowances": {}}
    gw3 = ClobGateway(client, funder_address=FUNDER, onchain_balance_provider=broken)
    assert asyncio.run(gw3.get_balance_allowance()).balance_micro == 0

    # No provider/rpc/funder returns 0.
    gw4 = ClobGateway(client)
    assert asyncio.run(gw4.get_balance_allowance()).balance_micro == 0


def test_fetch_onchain_pusd_balance_rpc_paths() -> None:
    from turbo_edge_live.gateway import (
        PUSD_ADDRESS,
        _encode_balance_of_data,
        fetch_onchain_pusd_balance,
    )

    data = _encode_balance_of_data(FUNDER)
    assert data.startswith("0x70a08231")
    assert data.endswith(FUNDER[2:].lower())
    assert len(data) == 2 + 8 + 64
    with pytest.raises(ValueError, match="address"):
        _encode_balance_of_data("0x1234")

    class Resp:
        def __init__(self, status: int = 200, payload: Any = None) -> None:
            self.status_code = status
            self.payload = payload

        def json(self) -> Any:
            if isinstance(self.payload, Exception):
                raise self.payload
            return self.payload

    class Http:
        def __init__(self, response: Any) -> None:
            self.response = response
            self.calls: list[dict[str, Any]] = []
            self.closed = False

        async def post(self, url: str, json: dict[str, Any]) -> Any:
            self.calls.append({"url": url, "json": json})
            if isinstance(self.response, Exception):
                raise self.response
            return self.response

        async def aclose(self) -> None:
            self.closed = True

    http = Http(Resp(payload={"result": hex(40_080_000)}))
    assert asyncio.run(fetch_onchain_pusd_balance("https://rpc", FUNDER, http=http)) == 40_080_000
    assert http.calls[0]["url"] == "https://rpc"
    body = http.calls[0]["json"]
    assert body["method"] == "eth_call"
    assert body["params"][0]["to"] == PUSD_ADDRESS
    assert body["params"][0]["data"] == data

    for response in [
        Resp(status=500),
        Resp(payload={"error": {"code": -1}}),
        Resp(payload={"result": "bad"}),
        Resp(payload=ValueError("bad json")),
        RuntimeError("network"),
    ]:
        assert asyncio.run(fetch_onchain_pusd_balance("https://rpc", FUNDER, http=Http(response))) is None
    assert asyncio.run(fetch_onchain_pusd_balance("", FUNDER)) is None
    assert asyncio.run(fetch_onchain_pusd_balance("https://rpc", "")) is None
    zero = Http(Resp(payload={"result": "0x0"}))
    assert asyncio.run(fetch_onchain_pusd_balance("https://rpc", FUNDER, http=zero)) == 0


def test_verify_signed_order_signature_types() -> None:
    from tests.test_gateway import TOKEN, make_signed
    from turbo_edge_live.gateway import ClobGateway, OrderValidationError

    # Deposit wallet (3): maker == signer == funder.
    deposit = make_signed(maker=FUNDER, signer=FUNDER, signature_type=3)
    ClobGateway._verify_signed_order(
        deposit,
        token_id=TOKEN,
        limit_price=Decimal("0.45"),
        shares=5,
        expected_owner=FUNDER,
        signature_type=3,
    )
    with pytest.raises(OrderValidationError, match="signature_type"):
        ClobGateway._verify_signed_order(
            deposit, token_id=TOKEN, limit_price=Decimal("0.45"), shares=5, signature_type=0
        )
    with pytest.raises(OrderValidationError, match="maker == signer"):
        ClobGateway._verify_signed_order(
            make_signed(maker=FUNDER, signer=SIGNER, signature_type=3),
            token_id=TOKEN,
            limit_price=Decimal("0.45"),
            shares=5,
            expected_owner=FUNDER,
            signature_type=3,
        )

    # Proxy (1) / Safe (2): maker is funder, signer is the EOA key.
    for st in (1, 2):
        signed = make_signed(maker=FUNDER, signer=SIGNER, signature_type=st)
        ClobGateway._verify_signed_order(
            signed,
            token_id=TOKEN,
            limit_price=Decimal("0.45"),
            shares=5,
            expected_owner=FUNDER,
            expected_signer=SIGNER,
            signature_type=st,
        )
        with pytest.raises(OrderValidationError, match="signer does not match"):
            ClobGateway._verify_signed_order(
                make_signed(maker=FUNDER, signer="0x" + "22" * 20, signature_type=st),
                token_id=TOKEN,
                limit_price=Decimal("0.45"),
                shares=5,
                expected_owner=FUNDER,
                expected_signer=SIGNER,
                signature_type=st,
            )


# --------------------------------------------------------- approvals / CLI


def test_approval_manager_funder_verifies_only_without_gas_tx() -> None:
    from turbo_edge_live.approvals import MAX_UINT256, ApprovalManager
    from turbo_edge_live.gateway import CTF_EXCHANGE_ADDRESS

    class FunderChain:
        owner = SIGNER

        def __init__(self, allowance: int, ctf: bool) -> None:
            self.funder_address = FUNDER
            self.signature_type = 3
            self._allowance = allowance
            self._ctf = ctf
            self.calls: list[tuple[Any, ...]] = []

        def pusd_allowance(self, owner: str, spender: str) -> int:
            self.calls.append(("allowance", owner, spender))
            return self._allowance

        def ctf_is_approved_for_all(self, owner: str, operator: str) -> bool:
            self.calls.append(("ctf", owner, operator))
            return self._ctf

        def approve_pusd(self, spender: str, amount: int) -> str:
            raise AssertionError("must not send approve tx in funder verify-only mode")

        def set_ctf_approval_for_all(self, operator: str, approved: bool) -> str:
            raise AssertionError("must not send CTF approval tx in funder verify-only mode")

    chain = FunderChain(MAX_UINT256, True)
    report = ApprovalManager(chain).ensure_approvals()
    assert report.owner == FUNDER
    assert report.fully_approved is True
    assert report.pusd_approve_tx is None and report.ctf_approve_tx is None
    assert ("allowance", FUNDER, CTF_EXCHANGE_ADDRESS) in chain.calls
    assert ("ctf", FUNDER, CTF_EXCHANGE_ADDRESS) in chain.calls

    incomplete = ApprovalManager(FunderChain(0, False)).ensure_approvals()
    assert incomplete.owner == FUNDER
    assert incomplete.fully_approved is False
    assert incomplete.pusd_approve_tx is None and incomplete.ctf_approve_tx is None


def test_web3_chain_configure_funder_uses_funder_for_balances() -> None:
    from tests.test_risk_workers_approvals import _chain, _fn_call
    from turbo_edge_live.approvals import PUSD_ADDRESS

    chain, w3 = _chain()
    assert chain.funder_address == chain.owner and chain.signature_type == 0
    chain.configure_funder(FUNDER, 3)
    assert chain.funder_address == FUNDER and chain.signature_type == 3
    chain.configure_funder(None, 0)
    assert chain.funder_address == chain.owner and chain.signature_type == 0
    w3.eth.calls[f"{PUSD_ADDRESS}:balanceOf"] = _fn_call(40_080_000)
    assert chain.pusd_balance() == 40_080_000


def test_cli_approve_and_derive_keys_use_funder_profile(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from turbo_edge_live import cli
    from turbo_edge_live.approvals import MAX_UINT256

    configured: dict[str, Any] = {}

    class FakeChain:
        owner = SIGNER

        def __init__(self, rpc_url: str, private_key: str) -> None:
            self.rpc_url = rpc_url
            self.private_key = private_key
            self.funder_address = SIGNER
            self.signature_type = 0

        def configure_funder(self, funder: str, signature_type: int) -> None:
            configured["funder"] = funder
            configured["signature_type"] = signature_type
            self.funder_address = funder
            self.signature_type = signature_type

        def pusd_allowance(self, owner: str, spender: str) -> int:
            configured["allowance_owner"] = owner
            return MAX_UINT256

        def ctf_is_approved_for_all(self, owner: str, operator: str) -> bool:
            configured["ctf_owner"] = owner
            return True

        def approve_pusd(self, *args: Any) -> str:
            raise AssertionError("approve tx must not be sent for funder wallet")

    settings = cli.Settings(
        private_key=TEST_PRIVATE_KEY,
        polygon_rpc_url="https://rpc.invalid",
        funder_address=FUNDER,
        signature_type=3,
    )
    monkeypatch.setattr(cli, "Web3Chain", FakeChain)
    monkeypatch.setattr(cli, "_settings_for", lambda args: settings)

    assert cli.main(["approve"]) == 0
    assert configured["funder"] == FUNDER
    assert configured["signature_type"] == 3
    assert configured["allowance_owner"] == FUNDER
    assert configured["ctf_owner"] == FUNDER
    out = capsys.readouterr().out
    assert f"owner: {FUNDER}" in out
    assert "fully approved:        True" in out

    # derive-keys prints the funder binding alongside derived L2 creds.
    async def fake_derive(private_key: str, *, base_url: str) -> Any:
        return SimpleNamespace(env_lines=lambda: ("CLOB_API_KEY=k", "CLOB_API_SECRET=s", "CLOB_PASSPHRASE=p"))

    monkeypatch.setattr(cli, "derive_or_create_api_key", fake_derive)
    assert cli.main(["derive-keys"]) == 0
    out2 = capsys.readouterr().out
    assert f"FUNDER_ADDRESS={FUNDER}" in out2
    assert "SIGNATURE_TYPE=3" in out2
    assert TEST_PRIVATE_KEY not in out2


# ------------------------------------------------------------------- redeem


def test_funder_redeemer_uses_sdk_and_returns_tx_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    from turbo_edge_live import redeem as redeem_mod

    class Handle:
        transaction_hash = "0xhandle"

        async def wait(self) -> Any:
            return SimpleNamespace(transaction_hash="0xoutcome")

    class Client:
        def __init__(self) -> None:
            self.calls: list[str] = []
            self.closed = False

        async def redeem_positions(self, *, condition_id: str) -> Handle:
            self.calls.append(condition_id)
            return Handle()

        async def aclose(self) -> None:
            self.closed = True

    client = Client()

    async def fake_create_client(settings: Any) -> Client:
        return client

    monkeypatch.setattr(redeem_mod, "create_client", fake_create_client)
    settings = SimpleNamespace()
    assert asyncio.run(redeem_mod.redeem_condition_async(settings, "0xcond")) == "0xoutcome"
    assert client.calls == ["0xcond"]
    assert client.closed is True

    # Handle fallback hash when wait returns None.
    class HandleNoOutcome:
        transaction_hash = "0xhandle2"

        async def wait(self) -> None:
            return None

    class Client2(Client):
        async def redeem_positions(self, *, condition_id: str) -> HandleNoOutcome:
            self.calls.append(condition_id)
            return HandleNoOutcome()

    client2 = Client2()

    async def fake_create2(settings: Any) -> Client2:
        return client2

    monkeypatch.setattr(redeem_mod, "create_client", fake_create2)
    assert asyncio.run(redeem_mod.redeem_condition_async(settings, "0xc")) == "0xhandle2"

    # Missing tx hash raises cleanly.
    class HandleEmpty:
        transaction_hash = None

    class Client3(Client):
        async def redeem_positions(self, *, condition_id: str) -> HandleEmpty:
            self.calls.append(condition_id)
            return HandleEmpty()

    async def fake_create3(settings: Any) -> Client3:
        return Client3()

    monkeypatch.setattr(redeem_mod, "create_client", fake_create3)
    with pytest.raises(RuntimeError, match="no transaction hash"):
        asyncio.run(redeem_mod.redeem_condition_async(settings, "0xc"))
    with pytest.raises(ValueError, match="condition_id"):
        asyncio.run(redeem_mod.redeem_condition_async(settings, ""))


def test_funder_redeemer_sync_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    from turbo_edge_live import redeem as redeem_mod

    calls: list[str] = []

    async def fake_async(settings: Any, condition_id: str) -> str:
        calls.append(condition_id)
        return "0xsync"

    monkeypatch.setattr(redeem_mod, "redeem_condition_async", fake_async)
    redeemer = redeem_mod.FunderRedeemer(SimpleNamespace())

    # Normal worker-thread / sync path.
    assert redeemer.redeem_positions("0x1") == "0xsync"

    # Nested inside an already-running event loop.
    async def inside_loop() -> str:
        return redeemer.redeem_positions("0x2")

    assert asyncio.run(inside_loop()) == "0xsync"
    assert calls == ["0x1", "0x2"]
