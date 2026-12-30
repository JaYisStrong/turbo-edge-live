from __future__ import annotations

import asyncio
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from polymarket.errors import OrderHeartbeatMismatchError

from tests.conftest import TEST_PRIVATE_KEY
from turbo_edge_live.approvals import (
    CONDITIONAL_TOKENS_ADDRESS,
    MAX_UINT256,
    PUSD_ADDRESS,
    REQUIRED_ALLOWANCE,
    ApprovalError,
    ApprovalManager,
    ChainError,
    Web3Chain,
)
from turbo_edge_live.db import Database
from turbo_edge_live.domain import EquitySnapshot, Side
from turbo_edge_live.gateway import CTF_EXCHANGE_ADDRESS
from turbo_edge_live.heartbeat import HeartbeatError, HeartbeatService
from turbo_edge_live.markout import MarkoutWorker
from turbo_edge_live.redemption import RedemptionWorker
from turbo_edge_live.risk import RiskManager


def test_risk_manager_bootstrap_and_hwm_update_only_after_settlement(db: Database) -> None:
    rm = RiskManager()
    snap = EquitySnapshot(
        spendable_pusd_micro=80_000_000,
        open_order_collateral_micro=5_000_000,
        active_position_cost_micro=10_000_000,
        unredeemed_winning_payouts_micro=5_000_000,
    )
    assert snap.total_equity_micro == 100_000_000
    first = rm.evaluate(db, snap, 1_000)
    assert not first.kill_triggered and not first.killswitch_latched and not first.cancel_all
    assert first.high_water_mark_micro == 100_000_000
    assert first.kill_floor_micro == 90_000_000
    assert first.updated_ts == 1_000
    assert risk_state_event(db) == "risk_state_initialized"

    # No settlement: equity increase does not raise HWM
    higher = replace(snap, spendable_pusd_micro=100_000_000)
    untouched = rm.evaluate(db, higher, 2_000)
    assert untouched.high_water_mark_micro == 100_000_000
    assert untouched.kill_floor_micro == 90_000_000

    # Settlement: raises HWM and floor
    settled = replace(snap, spendable_pusd_micro=90_000_000)
    raised = rm.evaluate(db, settled, 3_000, settlement_completed=True)
    assert raised.high_water_mark_micro == 110_000_000
    assert raised.kill_floor_micro == 100_000_000
    assert raised.total_equity_micro == 110_000_000

    # settlement does not shrink HWM
    lower = replace(snap, spendable_pusd_micro=85_000_000)
    same = rm.evaluate(db, lower, 4_000, settlement_completed=True)
    assert same.high_water_mark_micro == 110_000_000
    assert same.kill_floor_micro == 100_000_000

    # Exactly at floor triggers kill switch (total = 100m)
    breach = replace(snap, spendable_pusd_micro=80_000_000)
    killed = rm.evaluate(db, breach, 5_000)
    assert killed.kill_triggered and killed.killswitch_latched and killed.cancel_all
    assert "kill_floor_breach" in (killed.reason or "")
    assert "equity=" in (killed.reason or "")
    assert RiskManager.state(db).killswitch_latched
    assert db.get_risk_state().killswitch_ts == 5_000

    # Further evaluations remain latched with no fresh cancel signal
    again = rm.evaluate(db, higher, 6_000)
    assert again.killswitch_latched and not again.kill_triggered and not again.cancel_all
    assert again.reason == killed.reason
    assert again.updated_ts == 5_000

    # Reset preserves HWM/floor and resumes evaluation
    db.reset_killswitch(7_000)
    resumed = rm.evaluate(db, higher, 8_000)
    assert not resumed.killswitch_latched and resumed.high_water_mark_micro == 110_000_000
    assert resumed.kill_floor_micro == 100_000_000


def risk_state_event(db: Database) -> str:
    return db.recent_events(1)[0]["kind"]


def test_risk_manager_mismatch_priority_and_custom_distance(db: Database) -> None:
    rm = RiskManager(kill_distance_micro=5_000_000)
    snap = EquitySnapshot(100_000_000, 0, 0, 0)
    res = rm.evaluate(db, snap, 100)
    assert res.kill_floor_micro == 95_000_000
    mismatch = rm.evaluate(
        db, replace(snap, spendable_pusd_micro=10_000_000), 200,
        mismatch_reasons=[" balance ", "", "   ", "orders"],
    )
    assert mismatch.kill_triggered and mismatch.cancel_all
    assert mismatch.reason == "reconciliation_mismatch: balance; orders"
    assert db.recent_events(1)[0]["kind"] == "killswitch_latched"
    # mismatch does not update HWM
    assert mismatch.high_water_mark_micro == 100_000_000
    assert RiskManager.state(db).killswitch_latched


def test_heartbeat_service_success_failure_health_mismatch() -> None:
    class GW:
        def __init__(self) -> None:
            self.calls: list[str] = []
            self.responses: list[Any] = []
            self.fail: Exception | None = None

        async def send_order_heartbeat(self, hb_id: str = ""):
            self.calls.append(hb_id)
            if self.fail is not None:
                e = self.fail
                self.fail = None
                raise e
            item = self.responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    async def run() -> None:
        now = [10_000]
        gw = GW()
        gw.responses = ["hb1"]
        hb = HeartbeatService(gw, clock_ms=lambda: now[0], interval_s=0.01)
        assert not hb.running and not hb.is_healthy()
        assert await hb.beat_once() is True
        assert hb.heartbeat_id == "hb1"
        assert hb.last_success_ms == 10_000 and hb.last_attempt_ms == 10_000
        assert hb.consecutive_failures == 0 and hb.last_error is None
        assert hb.is_healthy(19_000) and not hb.is_healthy(19_001)
        assert hb.is_healthy()
        assert gw.calls == [""]

        # heartbeat mismatch retries once with provided ID
        gw.calls.clear()
        gw.responses = [OrderHeartbeatMismatchError("hb2"), "hb2"]
        now[0] = 20_000
        assert await hb.beat_once() is True
        assert gw.calls == ["hb1", "hb2"]
        assert hb.heartbeat_id == "hb2"

        # failure increments and returns false
        gw.fail = RuntimeError("boom")
        assert await hb.beat_once() is False
        assert hb.consecutive_failures == 1
        assert "RuntimeError" in (hb.last_error or "")
        gw.responses = ["hb3"]
        assert await hb.beat_once() is True
        assert hb.consecutive_failures == 0 and hb.heartbeat_id == "hb3"

        # empty response rejected
        gw2 = GW()
        gw2.responses = ["", "valid"]
        hb2 = HeartbeatService(gw2, clock_ms=lambda: 1)
        assert await hb2.beat_once() is False
        assert "empty heartbeat_id" in (hb2.last_error or "")
        assert await hb2.beat_once() is True

        # start with failed initial heartbeat raises
        gw3 = GW()
        gw3.fail = RuntimeError("no")
        hb3 = HeartbeatService(gw3, interval_s=0.01)
        with pytest.raises(HeartbeatError, match="initial order heartbeat failed"):
            await hb3.start()
        assert not hb3.running

        # successful start runs periodic loop and stop cleanly
        gw4 = GW()
        gw4.responses = ["start", "tick", "tick2", "tick3", "tick4"]
        hb4 = HeartbeatService(gw4, interval_s=0.01)
        await hb4.start()
        assert hb4.running
        await hb4.start()  # idempotent while running
        await asyncio.sleep(0.035)
        await hb4.stop()
        assert not hb4.running
        assert len(gw4.calls) >= 2
        await hb4.stop()  # no-op

        # start without requiring initial beat still launches task
        gw5 = GW()
        hb5 = HeartbeatService(gw5, interval_s=0.01)
        await hb5.start(require_initial=False)
        assert hb5.running
        await hb5.stop()
        assert not hb5.running

    asyncio.run(run())


def test_markout_worker_processes_due_fills(db: Database) -> None:
    class Mid:
        def __init__(self) -> None:
            self.values: list[Any] = []
            self.calls: list[str] = []

        async def get_midpoint(self, token: str):
            self.calls.append(token)
            value = self.values.pop(0)
            if isinstance(value, Exception):
                raise value
            return value

    fill_id = db.insert_fill(
        order_id="o1", window_id="w1", asset="DOGE", side=Side.UP, token_id="tok",
        price=Decimal("0.45"), shares=Decimal("5"), notional_micro=2_250_000, filled_ts_ms=10_000,
    )

    async def run() -> None:
        mid = Mid()
        worker = MarkoutWorker(db, mid, clock_ms=lambda: 19_000)
        assert await worker.process_due() == 0  # before 10s horizon
        mid.values = [Decimal("0.46")]
        assert await worker.process_due(20_000) == 1
        fill = db.list_fills()[0]
        assert fill.markout_10s_mid == Decimal("0.46")
        assert fill.markout_30s_mid is None
        assert db.recent_events(1)[0]["kind"] == "markout_10s"
        assert await worker.process_due(30_000) == 0
        # 30s horizon with string response
        mid.values = ["0.47"]
        assert await worker.process_due(40_000) == 1
        assert db.list_fills()[0].markout_30s_mid == Decimal("0.47")
        assert db.recent_events(1)[0]["kind"] == "markout_30s"
        assert await worker.process_due(50_000) == 0
        # Provider failure leaves unrecorded
        fill2 = db.insert_fill(
            order_id="o2", window_id="w2", asset="SOL", side=Side.DOWN, token_id="tok2",
            price=Decimal("0.50"), shares=Decimal("5"), notional_micro=2_500_000, filled_ts_ms=60_000,
        )
        mid.values = [RuntimeError("down")]
        assert await worker.process_due(70_000) == 0
        mid.values = [RuntimeError("still down")]
        assert await worker.process_due(70_000) == 0
        # invalid conversion is also handled as provider failure
        mid.values = [object()]
        assert await worker.process_due(80_000) == 0
        # both horizons recorded for fills2/3 when far ahead
        fill3 = db.insert_fill(
            order_id="o3", window_id="w3", asset="XRP", side=Side.UP, token_id="tok3",
            price=Decimal("0.45"), shares=Decimal("5"), notional_micro=2_250_000, filled_ts_ms=90_000,
        )
        mid.values = [Decimal("0.48"), Decimal("0.49")]
        assert await worker.process_due(200_000) == 4
        # run loop process once and stop
        stop = asyncio.Event()
        task = asyncio.create_task(worker.run(stop, interval_s=0.01))
        await asyncio.sleep(0.02)
        stop.set()
        await task
        assert fill_id and fill2 and fill3

    asyncio.run(run())


def test_markout_conversion_error_handled(db: Database) -> None:
    class BadMid:
        async def get_midpoint(self, token: str):
            return "not-decimal"

    db.insert_fill(
        order_id="o1", window_id="w1", asset="DOGE", side=Side.UP, token_id="tok",
        price=Decimal("0.45"), shares=Decimal("5"), notional_micro=2_250_000, filled_ts_ms=1_000,
    )
    worker = MarkoutWorker(db, BadMid())
    assert asyncio.run(worker.process_due(20_000)) == 0
    assert db.list_fills()[0].markout_10s_mid is None


def _insert_winning_settlement(db: Database, *, condition_id: str = "0x" + "ab" * 32, window_id: str = "w1"):
    return db.insert_settlement(
        window_id=window_id, asset="DOGE", winning_side=Side.UP, payout_micro=5_000_000,
        cost_micro=2_250_000, settled_ts_ms=1000, condition_id=condition_id,
    )


def test_redemption_worker_success_failure_and_missing_condition(db: Database) -> None:
    class Redeemer:
        def __init__(self) -> None:
            self.results: list[Any] = []
            self.calls: list[str] = []

        def redeem_positions(self, condition_id: str):
            self.calls.append(condition_id)
            item = self.results.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    async def run() -> None:
        redeemer = Redeemer()
        worker = RedemptionWorker(db, redeemer, clock_ms=lambda: 5000)
        assert await worker.process_once() == 0

        s1 = _insert_winning_settlement(db, condition_id="0x" + "11" * 32, window_id="w1")
        redeemer.results = ["0xtx1"]
        assert await worker.process_once() == 1
        done = db.get_settlement_by_window("w1")
        assert done.redeemed_ts_ms == 5000 and done.redeem_tx_hash == "0xtx1"
        assert db.recent_events(1)[0]["kind"] == "redeem_succeeded"
        assert db.pending_redemptions() == []
        assert redeemer.calls == ["0x" + "11" * 32]

        s2 = _insert_winning_settlement(db, condition_id="", window_id="w2")
        assert await worker.process_once() == 0
        failed = db.get_settlement_by_window("w2")
        assert failed.last_redeem_error == "missing condition_id for redemption"
        assert failed.redeem_attempts == 1
        assert db.recent_events(1)[0]["kind"] == "redeem_failed"

        s3 = _insert_winning_settlement(db, condition_id="0x" + "33" * 32, window_id="w3")
        redeemer.results = [RuntimeError("rpc down"), "", "0xtx3"]
        assert await worker.process_once(6000) == 0
        failed3 = db.get_settlement_by_window("w3")
        assert "RuntimeError: rpc down" in (failed3.last_redeem_error or "")
        assert failed3.redeem_attempts == 1
        assert await worker.process_once(7000) == 0
        failed3 = db.get_settlement_by_window("w3")
        assert "empty transaction hash" in (failed3.last_redeem_error or "")
        assert failed3.redeem_attempts == 2
        assert await worker.process_once(8000) == 1
        done3 = db.get_settlement_by_window("w3")
        assert done3.redeemed_ts_ms == 8000 and done3.redeem_tx_hash == "0xtx3"
        assert done3.redeem_attempts == 3
        # non-winning settlement is not pending
        db.insert_settlement(
            window_id="w4", asset="SOL", winning_side=Side.DOWN, payout_micro=0,
            cost_micro=2_000_000, settled_ts_ms=1, condition_id="0x" + "44" * 32,
        )
        assert await worker.process_once(9000) == 0

        # run loop stops cleanly
        stop = asyncio.Event()
        task = asyncio.create_task(worker.run(stop, interval_s=0.01))
        await asyncio.sleep(0.015)
        stop.set()
        await task
        assert s1 and s2 and s3

    asyncio.run(run())


class FakeCall:
    def __init__(self, value: Any = None, tx: dict | None = None, error: Exception | None = None):
        self.value = value
        self.tx = tx if tx is not None else {"to": "x"}
        self.error = error
        self.called = False
        self.built_args = None

    def call(self):
        if self.error:
            raise self.error
        return self.value

    def build_transaction(self, extra: dict):
        if self.error:
            raise self.error
        self.built_args = extra
        return {**self.tx, **extra}


class FakeFn:
    def __init__(self, call: FakeCall):
        self._call = call

    def call(self):
        return self._call.call()

    def build_transaction(self, extra: dict):
        return self._call.build_transaction(extra)


class FakeFunctions:
    def __init__(self, parent: FakeEthContract):
        self.parent = parent

    def __getattr__(self, name: str):
        self.parent.function_names.append(name)
        return lambda *args: FakeFn(self.parent.next_call(name, args))


class FakeEthContract:
    def __init__(self, address: str, abi: list[dict[str, Any]], eth: FakeEth):
        self.address = address
        self.abi = abi
        self.eth = eth
        self.function_names: list[str] = []
        self.functions = FakeFunctions(self)

    def next_call(self, name: str, args: tuple) -> FakeCall:
        self.eth.contract_calls.append((self.address, name, args))
        key = f"{self.address}:{name}"
        queue = self.eth.calls.get(key)
        if isinstance(queue, list):
            return queue.pop(0)
        if isinstance(queue, FakeCall):
            return queue
        if callable(queue):
            return queue(*args)
        raise AssertionError(f"unexpected contract call {key}")


class FakeAccount:
    def __init__(self, address: str = "0x00000000000000000000000000000000000000aa", fail: bool = False):
        self.address = address
        self.fail = fail

    def from_key(self, key: str):
        if self.fail:
            raise ValueError("bad key")
        return SimpleNamespace(address=self.address)


class FakeEth:
    def __init__(self) -> None:
        self.calls: dict[str, Any] = {}
        self.contract_calls: list[tuple] = []
        self.contracts: list[FakeEthContract] = []
        self.account = SimpleNamespace(
            from_key=FakeAccount().from_key,
            sign_transaction=self._sign,
        )
        self.nonce = 7
        self.estimate_error: Exception | None = None
        self.gas_price_value: Any = 123
        self.gas_price_error: Exception | None = None
        self.receipt: Any = SimpleNamespace(status=1)
        self.tx_hash: Any = b"\x01\x02"
        self.send_error: Exception | None = None

    def _sign(self, tx: dict, private_key: str):
        self.signed_tx = tx
        self.signed_key = private_key
        return SimpleNamespace(raw_transaction=b"raw")

    def contract(self, address: str, abi: list[dict[str, Any]]):
        c = FakeEthContract(address, abi, self)
        self.contracts.append(c)
        return c

    def get_transaction_count(self, owner: str):
        self.nonce_owner = owner
        return self.nonce

    def estimate_gas(self, tx: dict):
        if self.estimate_error:
            raise self.estimate_error
        return 12345

    @property
    def gas_price(self):
        if self.gas_price_error:
            raise self.gas_price_error
        return self.gas_price_value

    def send_raw_transaction(self, raw: bytes):
        if self.send_error:
            raise self.send_error
        self.raw_sent = raw
        return self.tx_hash

    def wait_for_transaction_receipt(self, tx_hash: Any, timeout: int):
        self.waited = (tx_hash, timeout)
        return self.receipt


class FakeW3:
    def __init__(self, fail_key: bool = False):
        self.eth = FakeEth()
        self.eth.account = SimpleNamespace(
            from_key=FakeAccount(fail=fail_key).from_key,
            sign_transaction=self.eth._sign,
        )


def _chain(fail_key: bool = False) -> tuple[Web3Chain, FakeW3]:
    w3 = FakeW3(fail_key=fail_key)
    chain = Web3Chain("https://rpc.invalid", TEST_PRIVATE_KEY, chain_id=137, w3=w3)
    return chain, w3


def _fn_call(value: Any = None, *, tx: dict | None = None, error: Exception | None = None) -> FakeCall:
    return FakeCall(value=value, tx=tx, error=error)


def test_web3_chain_init_and_reads() -> None:
    chain, w3 = _chain()
    assert chain.owner == "0x00000000000000000000000000000000000000aa"
    assert chain.chain_id == 137
    # key without 0x normalized
    chain3 = Web3Chain("https://rpc", TEST_PRIVATE_KEY[2:], w3=w3)
    assert chain3._private_key.startswith("0x")
    with pytest.raises(ChainError, match="invalid PRIVATE_KEY"):
        _chain(fail_key=True)

    # Reads dispatch by contract address
    w3.eth.calls[f"{PUSD_ADDRESS}:balanceOf"] = _fn_call(999)
    assert chain.pusd_balance("0x00000000000000000000000000000000000000aa") == 999
    w3.eth.calls[f"{PUSD_ADDRESS}:balanceOf"] = _fn_call(0)
    assert chain.pusd_balance() == 0
    w3.eth.calls[f"{PUSD_ADDRESS}:allowance"] = _fn_call(555)
    assert chain.pusd_allowance(chain.owner, CTF_EXCHANGE_ADDRESS) == 555
    w3.eth.calls[f"{CONDITIONAL_TOKENS_ADDRESS}:isApprovedForAll"] = _fn_call(1)
    assert chain.ctf_is_approved_for_all(chain.owner, CTF_EXCHANGE_ADDRESS) is True
    w3.eth.calls[f"{CONDITIONAL_TOKENS_ADDRESS}:isApprovedForAll"] = _fn_call(0)
    assert chain.ctf_is_approved_for_all(chain.owner, CTF_EXCHANGE_ADDRESS) is False

    # Read errors wrapped
    w3.eth.calls[f"{PUSD_ADDRESS}:balanceOf"] = _fn_call(error=RuntimeError("rpc"))
    with pytest.raises(ChainError, match="pUSD balance read failed"):
        chain.pusd_balance()
    w3.eth.calls[f"{PUSD_ADDRESS}:allowance"] = _fn_call(error=RuntimeError("rpc"))
    with pytest.raises(ChainError, match="pUSD allowance read failed"):
        chain.pusd_allowance(chain.owner, CTF_EXCHANGE_ADDRESS)
    w3.eth.calls[f"{CONDITIONAL_TOKENS_ADDRESS}:isApprovedForAll"] = _fn_call(error=RuntimeError("rpc"))
    with pytest.raises(ChainError, match="CTF approval read failed"):
        chain.ctf_is_approved_for_all(chain.owner, CTF_EXCHANGE_ADDRESS)


def test_web3_chain_send_transaction_paths_and_approvals() -> None:
    chain, w3 = _chain()
    # approve: builds tx, adds gas + gasPrice, signs, waits receipt, returns hex
    w3.eth.calls[f"{PUSD_ADDRESS}:approve"] = _fn_call(tx={"gas": 100})
    tx_hash = chain.approve_pusd(CTF_EXCHANGE_ADDRESS, 123)
    assert tx_hash == "0102"
    assert w3.eth.signed_tx["gas"] == 100
    assert w3.eth.signed_tx["gasPrice"] == 123
    assert w3.eth.signed_tx["nonce"] == 7 and w3.eth.signed_tx["chainId"] == 137
    assert w3.eth.signed_key == chain._private_key
    assert w3.eth.raw_sent == b"raw"

    # missing gas estimated; gas price failure suppressed; bytes tx hash via rawTransaction
    w3.eth.calls[f"{CONDITIONAL_TOKENS_ADDRESS}:setApprovalForAll"] = _fn_call(tx={})
    w3.eth.gas_price_error = RuntimeError("no gas")
    w3.eth.tx_hash = b"\xaa\xbb"
    # signed object rawTransaction fallback
    orig_sign = w3.eth.account.sign_transaction

    def alt_sign(tx, private_key):
        w3.eth.signed_tx = tx
        return SimpleNamespace(rawTransaction=b"raw2")

    w3.eth.account.sign_transaction = alt_sign
    try:
        tx_hash2 = chain.set_ctf_approval_for_all(CTF_EXCHANGE_ADDRESS, True)
    finally:
        w3.eth.account.sign_transaction = orig_sign
        w3.eth.gas_price_error = None
    assert tx_hash2 == "aabb"
    assert w3.eth.signed_tx["gas"] == 12345

    # estimate failure falls back 250_000; dict receipt status and missing status fail
    w3.eth.estimate_error = RuntimeError("cannot estimate")
    w3.eth.calls[f"{PUSD_ADDRESS}:approve"] = _fn_call(tx={"maxFeePerGas": 1})
    w3.eth.receipt = {"status": 1}
    assert chain.approve_pusd(CTF_EXCHANGE_ADDRESS) == "aabb"
    assert w3.eth.signed_tx["gas"] == 250_000
    assert "gasPrice" not in w3.eth.signed_tx
    w3.eth.estimate_error = None
    w3.eth.calls[f"{PUSD_ADDRESS}:approve"] = _fn_call(tx={"gas": 1})
    w3.eth.receipt = SimpleNamespace(status=0)
    with pytest.raises(ChainError, match="transaction reverted"):
        chain.approve_pusd(CTF_EXCHANGE_ADDRESS)
    w3.eth.receipt = {}
    with pytest.raises(ChainError, match="transaction reverted"):
        chain.approve_pusd(CTF_EXCHANGE_ADDRESS)
    # Sign/send errors wrapped
    w3.eth.calls[f"{PUSD_ADDRESS}:approve"] = _fn_call(error=RuntimeError("build failed"))
    with pytest.raises(ChainError, match="transaction failed"):
        chain.approve_pusd(CTF_EXCHANGE_ADDRESS)
    w3.eth.calls[f"{PUSD_ADDRESS}:approve"] = _fn_call(tx={"gas": 1})
    w3.eth.send_error = RuntimeError("send failed")
    with pytest.raises(ChainError, match="transaction failed"):
        chain.approve_pusd(CTF_EXCHANGE_ADDRESS)


def test_redeem_positions_and_validation() -> None:
    chain, w3 = _chain()
    # contract function returns call; fake EthContract lambda ignores args; record via closure
    seen: list[tuple] = []

    def build(*args):
        seen.append(args)
        return _fn_call(tx={"gas": 10})

    contract_holder: list[FakeEthContract] = []

    def contract(address: str, abi: list[dict]):
        c = FakeEthContract(address, abi, w3.eth)
        contract_holder.append(c)
        # override next_call matching
        def next_call(name: str, args: tuple):
            seen.append((name, args))
            return _fn_call(tx={"gas": 10})

        c.next_call = next_call  # type: ignore[method-assign]
        return c

    w3.eth.contract = contract  # type: ignore[method-assign]
    condition = "0x" + "ab" * 32
    tx_hash = chain.redeem_positions(condition)
    assert tx_hash == "0102"
    redeem_call = next(x for x in seen if x[0] == "redeemPositions")
    args = redeem_call[1]
    assert args[0] == Web3ProtocolChecksum(PUSD_ADDRESS)
    assert args[1] == b"\x00" * 32
    assert args[2] == bytes.fromhex("ab" * 32)
    assert args[3] == [1, 2]
    # condition without 0x and explicit parent
    seen.clear()
    assert chain.redeem_positions("cd" * 32, parent_collection_id=b"\x01" * 32) == "0102"
    args = next(x for x in seen if x[0] == "redeemPositions")[1]
    assert args[1] == b"\x01" * 32
    with pytest.raises(ChainError, match="bytes32 hex"):
        chain.redeem_positions("0x1234")
    with pytest.raises(ChainError, match="parentCollectionId"):
        chain.redeem_positions(condition, parent_collection_id=b"short")


def Web3ProtocolChecksum(address: str) -> str:
    from web3 import Web3

    return Web3.to_checksum_address(address)


def test_approval_manager_verify_ensure_and_failures() -> None:
    class FakeChain:
        owner = "0xowner"

        def __init__(self) -> None:
            self.allowance = MAX_UINT256
            self.ctf = True
            self.allowance_after_approve: int | None = None
            self.ctf_after_approve: bool | None = None
            self.calls: list[tuple] = []

        def pusd_allowance(self, owner: str, spender: str) -> int:
            self.calls.append(("allowance", owner, spender))
            return self.allowance

        def ctf_is_approved_for_all(self, owner: str, operator: str) -> bool:
            self.calls.append(("ctf", owner, operator))
            if self.ctf_after_approve is not None and any(c[0] == "ctf_approve" for c in self.calls):
                return self.ctf_after_approve
            return self.ctf

        def approve_pusd(self, spender: str, amount: int) -> str:
            self.calls.append(("approve", spender, amount))
            if self.allowance_after_approve is not None:
                self.allowance = self.allowance_after_approve
            return "0xapprove"

        def set_ctf_approval_for_all(self, operator: str, approved: bool) -> str:
            self.calls.append(("ctf_approve", operator, approved))
            if self.ctf_after_approve is not None:
                self.ctf = self.ctf_after_approve
            return "0xctf"

    chain = FakeChain()
    mgr = ApprovalManager(chain)
    report = mgr.verify_approvals()
    assert report.owner == "0xowner" and report.fully_approved
    assert report.pusd_approve_tx is None and report.ctf_approve_tx is None
    report2 = mgr.verify_approvals("0xother")
    assert report2.owner == "0xother"

    # Ensure when already approved does nothing
    chain.calls.clear()
    ensured = mgr.ensure_approvals()
    assert ensured.fully_approved and ensured.pusd_approve_tx is None and ensured.ctf_approve_tx is None
    assert not any(c[0] in ("approve", "ctf_approve") for c in chain.calls)

    # Both approvals needed and then pass
    chain = FakeChain()
    chain.allowance = 5
    chain.allowance_after_approve = MAX_UINT256
    chain.ctf = False
    chain.ctf_after_approve = True
    mgr = ApprovalManager(chain)
    ensured = mgr.ensure_approvals("0xowner")
    assert ensured.pusd_allowance_before == 5
    assert ensured.pusd_allowance_after == MAX_UINT256
    assert ensured.pusd_approve_tx == "0xapprove"
    assert ensured.ctf_approved_before is False
    assert ensured.ctf_approved_after is True
    assert ensured.ctf_approve_tx == "0xctf"
    assert ensured.fully_approved
    assert ("approve", CTF_EXCHANGE_ADDRESS, MAX_UINT256) in chain.calls
    assert ("ctf_approve", CTF_EXCHANGE_ADDRESS, True) in chain.calls

    # Allowance verification failure
    chain = FakeChain()
    chain.allowance = 1
    chain.allowance_after_approve = 1
    with pytest.raises(ApprovalError, match="pUSD allowance verification failed"):
        ApprovalManager(chain).ensure_approvals()
    # CTF verification failure
    chain = FakeChain()
    chain.ctf = False
    chain.ctf_after_approve = False
    with pytest.raises(ApprovalError, match="setApprovalForAll verification failed"):
        ApprovalManager(chain).ensure_approvals()
    # Report property failure
    from turbo_edge_live.approvals import ApprovalReport

    bad = ApprovalReport("o", 0, REQUIRED_ALLOWANCE - 1, None, True, True, None)
    assert not bad.fully_approved
    bad2 = ApprovalReport("o", 0, REQUIRED_ALLOWANCE, None, False, False, None)
    assert not bad2.fully_approved
