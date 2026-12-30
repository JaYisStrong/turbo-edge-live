"""CLI entry point for turbo-edge-live.

Required commands:
- derive-keys
- approve
- smoke-test --asset DOGE --shares 5
- run
- report
- reset-killswitch
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from turbo_edge_live.approvals import ApprovalManager, Web3Chain, configure_chain_funder
from turbo_edge_live.config import ConfigError, Settings, load_settings
from turbo_edge_live.db import Database
from turbo_edge_live.domain import ALLOWED_ASSETS, Strategy
from turbo_edge_live.keys import KeyDerivationError, derive_or_create_api_key
from turbo_edge_live.live import run_live
from turbo_edge_live.report import render_report, report_json
from turbo_edge_live.smoke_test import SMOKE_SHARES, SmokeResult, run_smoke_test

log = logging.getLogger(__name__)


def _configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="turbo-edge-live",
        description="Polymarket CLOB V2 fair_value_maker live bot (DOGE/XRP/SOL only)",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Path to .env file (default: project root .env)",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "derive-keys",
        help="Derive/create CLOB API credentials and print them explicitly (never prints PRIVATE_KEY)",
    )

    sub.add_parser(
        "approve",
        help="Verify/set pUSD allowance and CTF setApprovalForAll for the CTF Exchange",
    )

    smoke = sub.add_parser(
        "smoke-test",
        help="Post one real-money post-only 5-share bid in $0.40-$0.50, monitor, settle, exit",
    )
    smoke.add_argument("--asset", default="DOGE", choices=list(ALLOWED_ASSETS))
    smoke.add_argument(
        "--shares",
        type=int,
        default=SMOKE_SHARES,
        help="Must be exactly 5 shares per order",
    )

    sub.add_parser("run", help="Run the live fair_value_maker bot loop")

    report = sub.add_parser("report", help="Print risk, fills, settlements, and events from SQLite")
    report.add_argument("--json", action="store_true", help="Emit JSON instead of text")
    report.add_argument("--limit", type=int, default=20, help="Number of rows per section")

    sub.add_parser(
        "reset-killswitch",
        help="Clear killswitch latch/reason while preserving high-water-mark and kill floor",
    )

    reset_breaker = sub.add_parser(
        "reset-breaker",
        help="Clear a strategy's 2-consecutive-loss breaker (or all strategies)",
    )
    reset_breaker.add_argument(
        "--strategy",
        required=True,
        choices=[Strategy.FAIR_VALUE_MAKER.value, Strategy.WINDOW_LOCK.value, "all"],
    )

    dashboard = sub.add_parser(
        "dashboard",
        help="Launch read-only live command center dashboard (no secrets, no trading)",
    )
    dashboard.add_argument("--port", type=int, default=8503, help="Dashboard port (default: 8503)")
    dashboard.add_argument(
        "--host", default="127.0.0.1", help="Dashboard bind host (default: 127.0.0.1)"
    )
    dashboard.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Override live SQLite path (read-only). Defaults to TURBO_EDGE_LIVE_DB_PATH/data/live_edge.db",
    )
    dashboard.add_argument(
        "--headless",
        action="store_true",
        help="Run Streamlit in headless mode (recommended for background/CI)",
    )
    return parser


def _settings_for(args: argparse.Namespace) -> Settings:
    return load_settings(env_file=args.env_file, require_credentials=False)


def _print_approval_report(manager: ApprovalManager, *, as_json: bool = False) -> int:
    report = manager.ensure_approvals()
    payload: dict[str, Any] = {
        "owner": report.owner,
        "pusd_allowance_before": report.pusd_allowance_before,
        "pusd_allowance_after": report.pusd_allowance_after,
        "pusd_approve_tx": report.pusd_approve_tx,
        "ctf_approved_before": report.ctf_approved_before,
        "ctf_approved_after": report.ctf_approved_after,
        "ctf_approve_tx": report.ctf_approve_tx,
        "fully_approved": report.fully_approved,
    }
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"owner: {report.owner}")
        print(f"pUSD allowance before: {report.pusd_allowance_before}")
        print(f"pUSD allowance after:  {report.pusd_allowance_after}")
        print(f"pUSD approve tx:       {report.pusd_approve_tx or 'not needed'}")
        print(f"CTF approved before:   {report.ctf_approved_before}")
        print(f"CTF approved after:    {report.ctf_approved_after}")
        print(f"CTF approve tx:        {report.ctf_approve_tx or 'not needed'}")
        print(f"fully approved:        {report.fully_approved}")
    return 0 if report.fully_approved else 1


def _smoke_payload(result: SmokeResult) -> dict[str, Any]:
    return {
        "success": result.success,
        "asset": result.asset,
        "shares": result.shares,
        "window_id": result.window_id,
        "side": result.side.value if result.side is not None else None,
        "token_id": result.token_id,
        "bid_price": str(result.bid_price) if result.bid_price is not None else None,
        "cost_micro": result.cost_micro,
        "order_id": result.order_id,
        "status": result.status,
        "filled_shares": str(result.filled_shares),
        "canceled_remaining": result.canceled_remaining,
        "winning_side": result.winning_side.value if result.winning_side is not None else None,
        "settlement_payout_micro": result.settlement_payout_micro,
        "redeemed_tx_hash": result.redeemed_tx_hash,
        "message": result.message,
    }


def _cmd_derive_keys(settings: Settings) -> int:
    private_key = settings.require_private_key()
    credentials = asyncio.run(
        derive_or_create_api_key(private_key, base_url=settings.clob_url)
    )
    for line in credentials.env_lines():
        print(line)
    # Show the funded Polymarket profile wallet binding used by the client.
    print(f"FUNDER_ADDRESS={settings.require_funder_address()}")
    print(f"SIGNATURE_TYPE={settings.signature_type}")
    return 0


def _cmd_approve(settings: Settings) -> int:
    private_key = settings.require_private_key()
    rpc_url = settings.require_rpc_url()
    chain = Web3Chain(rpc_url, private_key)
    if settings.funder_address:
        configure_chain_funder(
            chain,
            funder_address=settings.require_funder_address(),
            signature_type=settings.signature_type,
        )
    manager = ApprovalManager(chain)
    return _print_approval_report(manager)


def _cmd_smoke(settings: Settings, args: argparse.Namespace) -> int:
    if int(args.shares) != SMOKE_SHARES:
        print(
            f"error: smoke-test enforces exactly {SMOKE_SHARES} shares per order",
            file=sys.stderr,
        )
        return 2
    settings.require_trading_credentials()
    result = asyncio.run(
        run_smoke_test(settings, asset=args.asset, shares=int(args.shares))
    )
    print(json.dumps(_smoke_payload(result), indent=2, sort_keys=True))
    return 0 if result.success else 1


def _cmd_run(settings: Settings) -> int:
    settings.require_trading_credentials()
    try:
        summary = asyncio.run(run_live(settings))
    except KeyboardInterrupt:
        return 0
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


def _strategy_breaker_rows(db: Database) -> list[dict[str, Any]]:
    existing = {row["strategy"]: row for row in db.list_strategy_breakers()}
    rows: list[dict[str, Any]] = []
    for strategy in Strategy:
        row = existing.pop(strategy.value, None)
        if row is None:
            row = {
                "strategy": strategy.value,
                "consecutive_losses": 0,
                "halted": 0,
                "halt_reason": None,
                "updated_ts": 0,
            }
        rows.append(row)
    rows.extend(existing.values())
    return rows


def _cmd_report(settings: Settings, args: argparse.Namespace) -> int:
    db = Database(settings.db_path)
    try:
        limit = max(1, int(args.limit))
        breakers = _strategy_breaker_rows(db)
        if args.json:
            payload = json.loads(report_json(db, limit=limit))
            payload["strategy_breakers"] = breakers
            print(json.dumps(payload, indent=2, sort_keys=True, default=str))
        else:
            lines = [render_report(db, limit=limit), "", "strategy breakers:"]
            for row in breakers:
                lines.append(
                    f"  {row['strategy']} losses={row['consecutive_losses']} "
                    f"halted={bool(row['halted'])} reason={row['halt_reason']} "
                    f"updated_ts={row['updated_ts']}"
                )
            print("\n".join(lines))
    finally:
        db.close()
    return 0


def _cmd_reset_breaker(settings: Settings, args: argparse.Namespace) -> int:
    db = Database(settings.db_path)
    strategy = str(args.strategy)
    try:
        now_ms = int(time.time() * 1000)
        rows = db.reset_strategy_breaker(strategy, now_ms)
    finally:
        db.close()
    print(
        json.dumps(
            {"strategy": strategy, "reset": rows, "updated_ts": now_ms},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cmd_reset_killswitch(settings: Settings) -> int:
    db = Database(settings.db_path)
    try:
        now_ms = int(time.time() * 1000)
        state = db.reset_killswitch(now_ms)
    finally:
        db.close()
    print(
        json.dumps(
            {
                "killswitch_latched": state.killswitch_latched,
                "killswitch_reason": state.killswitch_reason,
                "high_water_mark_usdc": state.high_water_mark_micro,
                "kill_floor_usdc": state.kill_floor_micro,
                "updated_ts": state.updated_ts,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cmd_dashboard(settings: Settings, args: argparse.Namespace) -> int:
    """Launch the read-only Streamlit dashboard. Never touches secrets or trading."""
    dashboard_path = Path(__file__).with_name("dashboard.py")
    db_path = Path(args.db_path).expanduser() if args.db_path else settings.db_path
    env = os.environ.copy()
    env["TURBO_EDGE_LIVE_DB_PATH"] = str(db_path)
    # Explicitly do not pass through secrets; dashboard must be read-only.
    # (We do not need to scrub parent env for local dev, but we never load .env here.)
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(dashboard_path),
        "--server.port",
        str(int(args.port)),
        "--server.address",
        str(args.host),
        "--server.headless",
        "true" if args.headless else "false",
    ]
    print(f"Starting turbo-edge-live dashboard (read-only) on http://{args.host}:{int(args.port)}")
    print(f"DB: {db_path}")
    try:
        completed = subprocess.run(cmd, env=env, check=False)
    except KeyboardInterrupt:
        return 0
    return int(completed.returncode)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if getattr(args, "command", None) in {"run", "smoke-test", "derive-keys", "approve"}:
        _configure_logging(bool(args.verbose))
    try:
        settings = _settings_for(args)
        if args.command == "derive-keys":
            return _cmd_derive_keys(settings)
        if args.command == "approve":
            return _cmd_approve(settings)
        if args.command == "smoke-test":
            return _cmd_smoke(settings, args)
        if args.command == "run":
            return _cmd_run(settings)
        if args.command == "report":
            return _cmd_report(settings, args)
        if args.command == "reset-killswitch":
            return _cmd_reset_killswitch(settings)
        if args.command == "reset-breaker":
            return _cmd_reset_breaker(settings, args)
        if args.command == "dashboard":
            return _cmd_dashboard(settings, args)
        parser.error(f"unknown command: {args.command}")
        return 2
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    except KeyDerivationError as exc:
        print(f"derive-keys error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        log.debug("command failed", exc_info=True)
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


__all__ = ["build_parser", "main"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
