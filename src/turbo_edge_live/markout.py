"""Post-fill markout logger: Polymarket mid at +10s and +30s into SQLite fills."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from decimal import Decimal
from typing import Any

from turbo_edge_live.db import Database

log = logging.getLogger(__name__)


class MarkoutWorker:
    def __init__(
        self,
        db: Database,
        midpoint_provider: Any,
        *,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self.db = db
        self.midpoint_provider = midpoint_provider
        self.clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._retry_after_ms: dict[int, int] = {}
        self._fail_counts: dict[int, int] = {}

    async def process_due(self, now_ms: int | None = None) -> int:
        now = self.clock_ms() if now_ms is None else int(now_ms)
        due = self.db.fills_due_for_markout(now)
        updated = 0
        for fill in due:
            if self._fail_counts.get(fill.id, 0) >= 10:
                continue
            if now < self._retry_after_ms.get(fill.id, 0):
                continue
            horizons: list[int] = []
            if fill.markout_10s_mid is None and fill.filled_ts_ms + 10_000 <= now:
                horizons.append(10)
            if fill.markout_30s_mid is None and fill.filled_ts_ms + 30_000 <= now:
                horizons.append(30)
            if not horizons:
                continue
            try:
                mid = await self.midpoint_provider.get_midpoint(fill.token_id)
                if not isinstance(mid, Decimal):
                    mid = Decimal(str(mid))
            except Exception as exc:
                self._fail_counts[fill.id] = self._fail_counts.get(fill.id, 0) + 1
                self._retry_after_ms[fill.id] = now + 30_000
                log.warning("markout midpoint failed for fill %s: %s", fill.id, type(exc).__name__)
                continue
            self._fail_counts.pop(fill.id, None)
            self._retry_after_ms.pop(fill.id, None)
            for horizon in horizons:
                self.db.record_markout(fill.id, horizon, mid, now)
                updated += 1
                self.db.add_event(
                    f"markout_{horizon}s",
                    {
                        "fill_id": fill.id,
                        "order_id": fill.order_id,
                        "token_id": fill.token_id,
                        "mid": str(mid),
                    },
                    now,
                )
        return updated

    async def run(self, stop_event: asyncio.Event, *, interval_s: float = 0.5) -> None:
        while not stop_event.is_set():
            try:
                await self.process_due()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("markout worker error: %s: %s", type(exc).__name__, exc)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop_event.wait(), timeout=interval_s)
