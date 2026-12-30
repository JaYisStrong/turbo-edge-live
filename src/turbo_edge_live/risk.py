"""Trailing high-water-mark risk floor, reconciliation mismatch latch, and kill switch."""

from __future__ import annotations

from collections.abc import Iterable

from turbo_edge_live.db import KILL_DISTANCE_MICRO, Database
from turbo_edge_live.domain import EquitySnapshot, RiskDecision, RiskState
from turbo_edge_live.money import format_usdc


class RiskManager:
    """Evaluates total equity and latches a persistent kill switch on breach/mismatch.

    - HWM bootstraps from the first observed total equity snapshot.
    - HWM only increases after a settled window (``settlement_completed=True``).
    - kill_floor = HWM - 10_000_000 micro-USDC ($10).
    - At total equity <= kill_floor or on any reconciliation mismatch, the
      killswitch latches and the caller must immediately cancel all open orders.
    """

    def __init__(self, kill_distance_micro: int = KILL_DISTANCE_MICRO) -> None:
        self.kill_distance_micro = int(kill_distance_micro)

    def evaluate(
        self,
        db: Database,
        snapshot: EquitySnapshot,
        now_ms: int,
        *,
        settlement_completed: bool = False,
        mismatch_reasons: Iterable[str] = (),
    ) -> RiskDecision:
        reasons = [
            stripped
            for reason in mismatch_reasons
            if (stripped := str(reason).strip())
        ]
        total = snapshot.total_equity_micro
        state = db.get_risk_state()

        if state is None:
            initial_floor = total - self.kill_distance_micro
            state = db.insert_risk_state(
                total, updated_ts=now_ms, kill_floor_micro=initial_floor
            )
            db.add_event(
                "risk_state_initialized",
                {
                    "high_water_mark_micro": state.high_water_mark_micro,
                    "kill_floor_micro": state.kill_floor_micro,
                    "total_equity_micro": total,
                },
                now_ms,
            )

        hwm = state.high_water_mark_micro
        floor = state.kill_floor_micro
        latched = state.killswitch_latched
        reason_out = state.killswitch_reason
        triggered = False

        if latched:
            return RiskDecision(
                high_water_mark_micro=hwm,
                kill_floor_micro=floor,
                total_equity_micro=total,
                killswitch_latched=True,
                kill_triggered=False,
                cancel_all=False,
                reason=reason_out,
                updated_ts=state.updated_ts,
            )

        if reasons:
            reason_out = "reconciliation_mismatch: " + "; ".join(reasons)
            triggered = True
        elif total <= floor:
            reason_out = (
                f"kill_floor_breach: equity={format_usdc(total)} "
                f"({total} micro) <= floor={format_usdc(floor)} ({floor} micro)"
            )
            triggered = True
        elif settlement_completed and total > hwm:
            hwm = total
            floor = hwm - self.kill_distance_micro

        if triggered:
            updated = db.update_risk_state(
                high_water_mark_micro=hwm,
                kill_floor_micro=floor,
                killswitch_latched=True,
                killswitch_reason=reason_out,
                killswitch_ts=now_ms,
                updated_ts=now_ms,
            )
            db.add_event(
                "killswitch_latched",
                {
                    "reason": reason_out,
                    "total_equity_micro": total,
                    "high_water_mark_micro": hwm,
                    "kill_floor_micro": floor,
                },
                now_ms,
            )
            return RiskDecision(
                high_water_mark_micro=updated.high_water_mark_micro,
                kill_floor_micro=updated.kill_floor_micro,
                total_equity_micro=total,
                killswitch_latched=True,
                kill_triggered=True,
                cancel_all=True,
                reason=reason_out,
                updated_ts=updated.updated_ts,
            )

        updated = db.update_risk_state(
            high_water_mark_micro=hwm,
            kill_floor_micro=floor,
            killswitch_latched=False,
            killswitch_reason=None,
            killswitch_ts=None,
            updated_ts=now_ms,
        )
        return RiskDecision(
            high_water_mark_micro=updated.high_water_mark_micro,
            kill_floor_micro=updated.kill_floor_micro,
            total_equity_micro=total,
            killswitch_latched=False,
            kill_triggered=False,
            cancel_all=False,
            reason=None,
            updated_ts=updated.updated_ts,
        )

    @staticmethod
    def state(db: Database) -> RiskState | None:
        return db.get_risk_state()
