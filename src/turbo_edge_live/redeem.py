"""Funder-aware on-chain redemption helpers for Deposit/Proxy/Safe wallets.

For Polymarket profile wallets (``SIGNATURE_TYPE != 0``) winning Conditional
Tokens live in ``FUNDER_ADDRESS``, not on the signer EOA. The official SDK
executes redemption through the authenticated wallet (using the gasless
relayer for Deposit/Proxy/Safe wallets), so no POL gas is required on the
signer EOA.
"""

from __future__ import annotations

import asyncio
import inspect
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from turbo_edge_live.config import Settings
from turbo_edge_live.gateway import create_client


def _extract_tx_hash(outcome: Any, handle: Any = None) -> str:
    for name in ("transaction_hash", "transactionHash"):
        for obj in (outcome, handle):
            if obj is None:
                continue
            value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
            if isinstance(value, str) and value:
                return value
    raise RuntimeError("redeem_positions returned no transaction hash")


async def redeem_condition_async(settings: Settings, condition_id: str) -> str:
    """Redeem one resolved condition using the funded Polymarket profile wallet."""
    if not condition_id:
        raise ValueError("condition_id is required")
    client = await create_client(settings)
    try:
        handle = await client.redeem_positions(condition_id=str(condition_id))
        outcome = None
        wait = getattr(handle, "wait", None)
        if callable(wait):
            result = wait()
            outcome = await result if inspect.isawaitable(result) else result
        return _extract_tx_hash(outcome, handle)
    finally:
        aclose = getattr(client, "aclose", None) or getattr(client, "close", None)
        if callable(aclose):
            try:
                result = aclose()
                if inspect.isawaitable(result):
                    await result
            except Exception:
                pass


class FunderRedeemer:
    """Synchronous adapter compatible with RedemptionWorker/SmokeTest calling
    ``redeem_positions(condition_id) -> tx_hash`` from a worker thread."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def redeem_positions(self, condition_id: str) -> str:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(redeem_condition_async(self.settings, condition_id))
        # Called from within an active loop: isolate on a helper thread.
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                asyncio.run, redeem_condition_async(self.settings, condition_id)
            ).result()


__all__ = ["FunderRedeemer", "redeem_condition_async"]
