"""In-process async order-heartbeat service (POST /v1/heartbeats via SDK).

The exchange auto-cancels all open orders after 10 seconds without an accepted
heartbeat. The service sends an initial heartbeat immediately on ``start`` and
then every 5 seconds, retaining the returned ``heartbeat_id`` for the next call.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from typing import Any

from polymarket.errors import OrderHeartbeatMismatchError

log = logging.getLogger(__name__)

HEARTBEAT_INTERVAL_SECONDS = 3.0
HEARTBEAT_MAX_HEALTH_AGE_MS = 9_000


class HeartbeatError(RuntimeError):
    """Heartbeat could not be armed at startup."""


class HeartbeatService:
    def __init__(
        self,
        gateway: Any,
        *,
        interval_s: float = HEARTBEAT_INTERVAL_SECONDS,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self.gateway = gateway
        self.interval_s = float(interval_s)
        self.clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self.heartbeat_id = ""
        self.last_success_ms: int | None = None
        self.last_attempt_ms: int | None = None
        self.consecutive_failures = 0
        self.last_error: str | None = None
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def is_healthy(self, now_ms: int | None = None) -> bool:
        if self.last_success_ms is None:
            return False
        now = self.clock_ms() if now_ms is None else int(now_ms)
        return now - self.last_success_ms <= HEARTBEAT_MAX_HEALTH_AGE_MS

    async def beat_once(self) -> bool:
        """Send one heartbeat; retries once explicitly on heartbeat-ID mismatch."""
        self.last_attempt_ms = self.clock_ms()
        try:
            try:
                new_id = await self.gateway.send_order_heartbeat(self.heartbeat_id)
            except OrderHeartbeatMismatchError as exc:
                self.heartbeat_id = exc.heartbeat_id
                new_id = await self.gateway.send_order_heartbeat(self.heartbeat_id)
        except Exception as exc:
            self.consecutive_failures += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            log.warning("order heartbeat failed: %s", self.last_error)
            return False
        if not isinstance(new_id, str) or not new_id:
            self.consecutive_failures += 1
            self.last_error = "gateway returned empty heartbeat_id"
            return False
        self.heartbeat_id = new_id
        self.last_success_ms = self.clock_ms()
        self.consecutive_failures = 0
        self.last_error = None
        return True

    async def _run(self) -> None:
        while not self._stop.is_set():
            delay = min(1.0, self.interval_s) if self.consecutive_failures > 0 else self.interval_s
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=delay)
                return
            except TimeoutError:
                pass
            if self._stop.is_set():
                return
            await self.beat_once()

    async def start(self, *, require_initial: bool = True) -> None:
        if self.running:
            return
        self._stop = asyncio.Event()
        if require_initial:
            ok = await self.beat_once()
            if not ok:
                raise HeartbeatError(
                    f"initial order heartbeat failed: {self.last_error or 'unknown error'}"
                )
        self._task = asyncio.create_task(self._run(), name="order-heartbeat")

    async def stop(self) -> None:
        self._stop.set()
        task, self._task = self._task, None
        if task is not None:
            try:
                await asyncio.wait_for(task, timeout=2.0)
            except (TimeoutError, asyncio.CancelledError):
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
