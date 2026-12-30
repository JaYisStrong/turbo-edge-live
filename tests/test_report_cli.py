from __future__ import annotations

import argparse
import json
import runpy
import sys
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import T0, make_settings, make_window
from turbo_edge_live import cli
from turbo_edge_live.approvals import ApprovalReport
from turbo_edge_live.config import ConfigError
from turbo_edge_live.db import Database
from turbo_edge_live.domain import OrderStatus, Side
from turbo_edge_live.keys import ApiKeyCredentials, KeyDerivationError
from turbo_edge_live.report import build_report, dataclass_dict, render_report, report_json
from turbo_edge_live.smoke_test import SmokeResult


def _seed_report_db(db: Database) -> None:
    now_ms = T0 * 1000 + 60_000
    window = db.upsert_window(make_window("DOGE", T0), now_ms)
    db.insert_risk_state(100_000_000, updated_ts=now_ms)
    db.update_risk_state(
        high_water_mark_micro=100_000_000,
        kill_floor_micro=90_000_000,
        killswitch_latched=True,
        killswitch_reason="floor",
        killswitch_ts=now_ms - 1,
        updated_ts=now_ms,
    )
    db.insert_order(
        order_id="ord-r",
        client_order_id="client-r",
        exchange_order_id="ord-r",
        window_id=window.window_id,
        asset="DOGE",
        token_id=window.up_token_id,
        side=Side.UP,
        limit_price=Decimal("0.55"),
        shares=5,
        status=OrderStatus.OPEN,
        placed_ts_ms=now_ms,
        entry_spot_mid=Decimal("0.1234"),
        signal_json='{"strategy":"fair_value_maker"}',
        now_ms=now_ms,
    )
    db.update_order_fill("ord-r", Decimal("2"), 1_100_000, now_ms + 1)
    fill_id = db.insert_fill(
        order_id="ord-r",
        window_id=window.window_id,
        asset="DOGE",
        side=Side.UP,
        token_id=window.up_token_id,
        price=Decimal("0.55"),
        shares=Decimal("2"),
        notional_micro=1_100_000,
        filled_ts_ms=now_ms + 2,
    )
    db.record_markout(fill_id, 10, Decimal("0.56"), now_ms + 12_000)
    db.record_markout(fill_id, 30, Decimal("0.58"), now_ms + 32_000)
    db.add_position_fill(
        window_id=window.window_id,
        asset="DOGE",
        token_id=window.up_token_id,
        side=Side.UP,
        shares=Decimal("2"),
        cost_micro=1_100_000,
        ts_ms=now_ms + 2,
    )
    settlement = db.insert_settlement(
        window_id=window.window_id,
        asset="DOGE",
        winning_side=Side.UP,
        payout_micro=2_000_000,
        cost_micro=1_100_000,
        settled_ts_ms=now_ms + 900_000,
        condition_id=window.condition_id,
    )
    db.mark_redeemed(settlement.id, "0xtx", now_ms + 900_001)
    db.add_event("unit_test_event", {"window": window.window_id}, now_ms)


def test_report_empty_database(db: Database) -> None:
    data = build_report(db, now_ms=1234, limit=5)
    assert data["generated_ts_ms"] == 1234
    assert data["risk"] is None
    assert data["active_position_cost_micro"] == 0
    assert data["unredeemed_winning_payouts_micro"] == 0
    assert data["working_orders"] == []
    assert data["active_positions"] == []
    assert data["recent_fills"] == []
    assert data["recent_settlements"] == []
    assert data["recent_events"] == []

    text = render_report(db, now_ms=1234)
    assert "risk: <uninitialized>" in text
    assert "working orders:\n  none" in text
    assert "active positions:\n  none" in text
    assert "recent fills:\n  none" in text
    assert "recent settlements:\n  none" in text
    assert "recent events:\n  none" in text

    parsed = json.loads(report_json(db, now_ms=1234))
    assert parsed == data


def test_report_populated_database(db: Database) -> None:
    _seed_report_db(db)
    data = build_report(db, now_ms=9999, limit=10)
    assert data["risk"]["high_water_mark_micro"] == 100_000_000
    assert data["risk"]["killswitch_latched"] is True
    assert data["risk"]["killswitch_reason"] == "floor"
    assert data["active_position_cost_micro"] == 1_100_000
    assert data["unredeemed_winning_payouts_micro"] == 0
    assert len(data["working_orders"]) == 1
    assert data["working_orders"][0]["order_id"] == "ord-r"
    assert len(data["active_positions"]) == 1
    assert data["active_positions"][0]["side"] == "Up"
    assert len(data["recent_fills"]) == 1
    assert data["recent_fills"][0]["markout_10s_mid"] == "0.56"
    assert data["recent_fills"][0]["markout_30s_mid"] == "0.58"
    assert len(data["recent_settlements"]) == 1
    assert data["recent_settlements"][0]["realized_pnl_micro"] == 900_000
    assert data["recent_settlements"][0]["redeem_tx_hash"] == "0xtx"
    assert len(data["recent_events"]) == 1

    text = render_report(db, now_ms=9999)
    assert "risk: hwm=" in text
    assert "latched=True" in text
    assert "ord-r DOGE Up price=0.55" in text
    assert "DOGE Up shares=2" in text
    assert "markout10=0.56 markout30=0.58" in text
    assert "winner=Up" in text
    assert "unit_test_event" in text
    assert "generated_ts_ms: 9999" in text

    parsed = json.loads(report_json(db, now_ms=9999))
    assert parsed["generated_ts_ms"] == 9999
    assert parsed["recent_fills"][0]["id"] == 1


def test_report_dataclass_dict_and_default_time(db: Database) -> None:
    @dataclass
    class Sample:
        value: int

    assert dataclass_dict(Sample(3)) == {"value": 3}
    data = build_report(db)
    assert isinstance(data["generated_ts_ms"], int)
    assert data["generated_ts_ms"] > 0


def test_report_unredeemed_and_short_markouts(db: Database) -> None:
    now_ms = T0 * 1000 + 10_000
    window = db.upsert_window(make_window("SOL", T0), now_ms)
    db.insert_fill(
        order_id="o1",
        window_id=window.window_id,
        asset="SOL",
        side=Side.DOWN,
        token_id=window.down_token_id,
        price=Decimal("0.40"),
        shares=Decimal("5"),
        notional_micro=2_000_000,
        filled_ts_ms=now_ms,
    )
    db.insert_settlement(
        window_id=window.window_id,
        asset="SOL",
        winning_side=Side.DOWN,
        payout_micro=5_000_000,
        cost_micro=2_000_000,
        settled_ts_ms=now_ms,
        condition_id=window.condition_id,
    )
    data = build_report(db, now_ms=now_ms)
    assert data["unredeemed_winning_payouts_micro"] == 5_000_000
    assert data["recent_fills"][0]["markout_10s_mid"] is None
    assert data["recent_fills"][0]["markout_30s_mid"] is None


def _smoke_result(success: bool = True, **overrides: Any) -> SmokeResult:
    base: dict[str, Any] = dict(
        success=success,
        asset="DOGE",
        shares=5,
        window_id="doge-updown-15m-1",
        side=Side.UP,
        token_id="DOGE-UP-TOKEN",
        bid_price=Decimal("0.45"),
        cost_micro=2_250_000,
        order_id="ord-s",
        status="settled" if success else "failed",
        filled_shares=Decimal("5"),
        canceled_remaining=False,
        winning_side=Side.UP if success else None,
        settlement_payout_micro=5_000_000 if success else None,
        redeemed_tx_hash="0xabc" if success else None,
        message="done",
    )
    base.update(overrides)
    return SmokeResult(**base)


def test_cli_parser_and_report_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    env_file = tmp_path / ".env"
    db_path = tmp_path / "cli.db"
    env_file.write_text(f"TURBO_EDGE_LIVE_DB_PATH={db_path}\n", encoding="utf-8")
    seed = Database(db_path)
    _seed_report_db(seed)
    seed.close()

    assert cli.main(["--env-file", str(env_file), "report"]) == 0
    text = capsys.readouterr().out
    assert "turbo-edge-live report" in text
    assert "ord-r" in text

    assert cli.main(["--env-file", str(env_file), "report", "--json", "--limit", "1"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["counts"]["orders"] == 1
    assert payload["counts"]["fills"] == 1

    assert cli.main(["--env-file", str(env_file), "report", "--json", "--limit", "0"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["recent_orders"]) == 1

    with pytest.raises(SystemExit) as exc:
        cli.main(["smoke-test", "--asset", "BTC"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([])


def test_cli_reset_killswitch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    env_file = tmp_path / ".env"
    db_path = tmp_path / "kill.db"
    env_file.write_text(f"TURBO_EDGE_LIVE_DB_PATH={db_path}\n", encoding="utf-8")
    seed = Database(db_path)
    seed.insert_risk_state(100_000_000, updated_ts=10)
    seed.update_risk_state(
        high_water_mark_micro=100_000_000,
        kill_floor_micro=90_000_000,
        killswitch_latched=True,
        killswitch_reason="mismatch",
        killswitch_ts=20,
        updated_ts=20,
    )
    seed.close()

    assert cli.main(["--env-file", str(env_file), "reset-killswitch"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["killswitch_latched"] is False
    assert payload["killswitch_reason"] is None
    assert payload["high_water_mark_usdc"] == 100_000_000
    assert payload["kill_floor_usdc"] == 90_000_000

    check = Database(db_path)
    state = check.get_risk_state()
    check.close()
    assert state is not None
    assert state.killswitch_latched is False
    assert state.high_water_mark_micro == 100_000_000


def test_cli_derive_keys(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = make_settings(Path("/tmp"))

    async def fake_derive(private_key: str, *, base_url: str) -> ApiKeyCredentials:
        assert private_key == settings.private_key
        assert base_url == settings.clob_url
        return ApiKeyCredentials("api-key", "api-secret", "api-pass")

    monkeypatch.setattr(cli, "derive_or_create_api_key", fake_derive)
    monkeypatch.setattr(cli, "_settings_for", lambda args: settings)
    assert cli.main(["derive-keys"]) == 0
    out = capsys.readouterr().out
    assert "CLOB_API_KEY=api-key" in out
    assert "CLOB_API_SECRET=api-secret" in out
    assert "CLOB_PASSPHRASE=api-pass" in out
    assert settings.private_key not in out

    async def failing_derive(private_key: str, *, base_url: str) -> ApiKeyCredentials:
        raise KeyDerivationError("bad auth")

    monkeypatch.setattr(cli, "derive_or_create_api_key", failing_derive)
    assert cli.main(["derive-keys"]) == 1
    err = capsys.readouterr().err
    assert "derive-keys error: bad auth" in err


def test_cli_approve_report_and_command(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = ApprovalReport(
        owner="0xowner",
        pusd_allowance_before=0,
        pusd_allowance_after=2**256 - 1,
        pusd_approve_tx="0xapprove",
        ctf_approved_before=False,
        ctf_approved_after=True,
        ctf_approve_tx="0xctf",
    )

    class FakeManager:
        def __init__(self, chain: Any) -> None:
            self.chain = chain

        def ensure_approvals(self) -> ApprovalReport:
            return report

    created: dict[str, Any] = {}

    class FakeChain:
        def __init__(self, rpc_url: str, private_key: str) -> None:
            created["chain"] = (rpc_url, private_key)

    monkeypatch.setattr(cli, "Web3Chain", FakeChain)
    monkeypatch.setattr(cli, "ApprovalManager", FakeManager)
    settings = make_settings(Path("/tmp"))
    monkeypatch.setattr(cli, "_settings_for", lambda args: settings)

    assert cli.main(["approve"]) == 0
    out = capsys.readouterr().out
    assert "owner: 0xowner" in out
    assert "pUSD approve tx:       0xapprove" in out
    assert "CTF approve tx:        0xctf" in out
    assert created["chain"] == (settings.polygon_rpc_url, settings.private_key)

    class IncompleteManager:
        def __init__(self, chain: Any) -> None:
            self.chain = chain

        def ensure_approvals(self) -> ApprovalReport:
            return ApprovalReport(
                owner="0xowner",
                pusd_allowance_before=0,
                pusd_allowance_after=0,
                pusd_approve_tx=None,
                ctf_approved_before=False,
                ctf_approved_after=False,
                ctf_approve_tx=None,
            )

    monkeypatch.setattr(cli, "ApprovalManager", IncompleteManager)
    assert cli.main(["approve"]) == 1
    out = capsys.readouterr().out
    assert "pUSD approve tx:       not needed" in out
    assert "CTF approve tx:        not needed" in out
    assert "fully approved:        False" in out

    assert cli._print_approval_report(FakeManager(FakeChain("rpc", "key")), as_json=True) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["fully_approved"] is True
    assert payload["pusd_approve_tx"] == "0xapprove"


def test_cli_smoke_command(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = make_settings(Path("/tmp"))
    calls: list[dict[str, Any]] = []

    async def fake_smoke(settings_arg: Any, *, asset: str, shares: int) -> SmokeResult:
        calls.append({"asset": asset, "shares": shares})
        return _smoke_result(asset=asset)

    monkeypatch.setattr(cli, "run_smoke_test", fake_smoke)
    monkeypatch.setattr(cli, "_settings_for", lambda args: settings)

    assert cli.main(["smoke-test", "--asset", "DOGE", "--shares", "5"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["success"] is True
    assert payload["side"] == "Up"
    assert payload["winning_side"] == "Up"
    assert payload["bid_price"] == "0.45"
    assert calls == [{"asset": "DOGE", "shares": 5}]

    async def fail_smoke(settings_arg: Any, *, asset: str, shares: int) -> SmokeResult:
        return _smoke_result(
            success=False,
            side=None,
            winning_side=None,
            bid_price=None,
            redeemed_tx_hash=None,
            status="rejected",
        )

    monkeypatch.setattr(cli, "run_smoke_test", fail_smoke)
    assert cli.main(["smoke-test", "--asset", "XRP"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["success"] is False
    assert payload["side"] is None
    assert payload["bid_price"] is None

    assert cli.main(["smoke-test", "--shares", "4"]) == 2
    err = capsys.readouterr().err
    assert "exactly 5 shares" in err


def test_cli_run_command(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = make_settings(Path("/tmp"))
    monkeypatch.setattr(cli, "_settings_for", lambda args: settings)

    async def fake_live(settings_arg: Any) -> dict[str, Any]:
        assert settings_arg is settings
        return {"clean_shutdown": True}

    monkeypatch.setattr(cli, "run_live", fake_live)
    assert cli.main(["--verbose", "run"]) == 0
    assert json.loads(capsys.readouterr().out) == {"clean_shutdown": True}

    async def interrupted(settings_arg: Any) -> dict[str, Any]:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_live", interrupted)
    assert cli.main(["run"]) == 0
    assert capsys.readouterr().out == ""


def test_cli_error_paths(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    no_creds = make_settings(Path("/tmp"), private_key=None, polygon_rpc_url=None)
    monkeypatch.setattr(cli, "_settings_for", lambda args: no_creds)
    assert cli.main(["smoke-test", "--shares", "5"]) == 2
    assert "config error" in capsys.readouterr().err
    assert cli.main(["run"]) == 2
    assert "config error" in capsys.readouterr().err

    def raise_config(args: argparse.Namespace) -> Any:
        raise ConfigError("broken env")

    monkeypatch.setattr(cli, "_settings_for", raise_config)
    assert cli.main(["report"]) == 2
    assert "config error: broken env" in capsys.readouterr().err

    def raise_interrupt(args: argparse.Namespace) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_settings_for", raise_interrupt)
    assert cli.main(["report"]) == 130
    assert capsys.readouterr().err == ""

    def raise_boom(args: argparse.Namespace) -> Any:
        raise RuntimeError("boom-secret-free")

    monkeypatch.setattr(cli, "_settings_for", raise_boom)
    assert cli.main(["report"]) == 1
    assert "error: RuntimeError: boom-secret-free" in capsys.readouterr().err


def test_cli_main_module_entrypoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "main", lambda argv=None: 7)
    monkeypatch.setattr(sys, "argv", ["turbo-edge-live", "report"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("turbo_edge_live.__main__", run_name="__main__")
    assert exc.value.code == 7


def test_cli_smoke_payload_roundtrip() -> None:
    result = _smoke_result(success=False, status="unknown")
    payload = cli._smoke_payload(result)
    assert payload["status"] == "unknown"
    assert payload["filled_shares"] == "5"
    assert payload["settlement_payout_micro"] is None
    success_payload = cli._smoke_payload(_smoke_result(success=True))
    assert success_payload["settlement_payout_micro"] == 5_000_000


def test_cli_approve_command_error_paths(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = make_settings(Path("/tmp"))
    monkeypatch.setattr(cli, "_settings_for", lambda args: settings)

    class ExplodingChain:
        def __init__(self, rpc_url: str, private_key: str) -> None:
            raise RuntimeError("rpc down")

    monkeypatch.setattr(cli, "Web3Chain", ExplodingChain)
    assert cli.main(["approve"]) == 1
    assert "error: RuntimeError: rpc down" in capsys.readouterr().err


def test_cli_settings_for_uses_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"TURBO_EDGE_LIVE_DB_PATH={tmp_path / 'x.db'}\nPRIVATE_KEY={'0x' + '22' * 32}\n",
        encoding="utf-8",
    )
    args = cli.build_parser().parse_args(["--env-file", str(env_file), "report"])
    settings = cli._settings_for(args)
    assert settings.db_path == tmp_path / "x.db"
    assert settings.private_key == "0x" + "22" * 32
