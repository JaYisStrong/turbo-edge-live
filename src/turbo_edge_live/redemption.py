"""Automated on-chain redemption worker for winning Conditional Tokens positions."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from typing import Any

from turbo_edge_live.db import Database

log = logging.getLogger(__name__)


class RedemptionWorker:
    """Claims settled winning positions back into spendable pUSD via redeemPositions.

    The redeemer is a synchronous adapter exposing
    ``redeem_positions(condition_id) -> tx_hash`` (``Web3Chain`` in production).
    Calls run in a worker thread so the async trading loop remains responsive.
    """

    def __init__(
        self,
        db: Database,
        redeemer: Any,
        *,
        clock_ms: Callable[[], int] | None = None,
        retry_interval_ms: int = 0,
    ) -> None:
        self.db = db
        self.redeemer = redeemer
        self.clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self.retry_interval_ms = int(retry_interval_ms)
        self._last_attempt_ms: dict[int, int] = {}

    async def process_once(self, now_ms: int | None = None) -> int:
        now = self.clock_ms() if now_ms is None else int(now_ms)
        pending = self.db.pending_redemptions()
        redeemed = 0
        for settlement in pending:
            if self.retry_interval_ms > 0:
                last_ms = self._last_attempt_ms.get(settlement.id)
                if last_ms is not None and now - last_ms < self.retry_interval_ms:
                    continue
            self._last_attempt_ms[settlement.id] = now
            if not settlement.condition_id:
                error = "missing condition_id for redemption"
                self.db.mark_redeem_failed(settlement.id, error)
                self.db.add_event(
                    "redeem_failed",
                    {"settlement_id": settlement.id, "window_id": settlement.window_id, "error": error},
                    now,
                )
                continue
            try:
                tx_hash = await asyncio.to_thread(
                    self.redeemer.redeem_positions, settlement.condition_id
                )
                if not isinstance(tx_hash, str) or not tx_hash:
                    raise RuntimeError("redeemer returned empty transaction hash")
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                self.db.mark_redeem_failed(settlement.id, error)
                self.db.add_event(
                    "redeem_failed",
                    {"settlement_id": settlement.id, "window_id": settlement.window_id, "error": error},
                    now,
                )
                log.warning("redemption failed for window %s: %s", settlement.window_id, error)
                continue
            self._last_attempt_ms.pop(settlement.id, None)
            self.db.mark_redeemed(settlement.id, tx_hash, now)
            self.db.add_event(
                "redeem_succeeded",
                {
                    "settlement_id": settlement.id,
                    "window_id": settlement.window_id,
                    "payout_micro": settlement.payout_micro,
                    "tx_hash": tx_hash,
                },
                now,
            )
            redeemed += 1
        return redeemed

    async def run(self, stop_event: asyncio.Event, *, interval_s: float = 5.0) -> None:
        while not stop_event.is_set():
            try:
                await self.process_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("redemption worker error: %s: %s", type(exc).__name__, exc)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop_event.wait(), timeout=interval_s)
