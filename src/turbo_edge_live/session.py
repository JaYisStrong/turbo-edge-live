"""PHT (Asia/Manila) session guard.

Rules:
- Block new entries from 00:00:00 through 05:29:59.999 PHT (allowed at 05:30:00).
- At 23:59 PHT automatically cancel all resting open orders and block new entries
  for the minute (wind-down safety extension before the midnight blackout).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, time
from zoneinfo import ZoneInfo

PHT = ZoneInfo("Asia/Manila")
BLACKOUT_START = time(0, 0)
BLACKOUT_END = time(5, 30)
WIND_DOWN_START = time(23, 59)


@dataclass(frozen=True, slots=True)
class SessionState:
    now_pht: datetime
    in_blackout: bool
    in_wind_down: bool
    cancel_all_due: bool
    entries_allowed: bool
    reason: str | None

    @property
    def pht_date(self) -> str:
        return self.now_pht.date().isoformat()

    @property
    def minute_key(self) -> str:
        return self.now_pht.strftime("%Y-%m-%dT%H:%M")


def now_utc_from_ms(now_ms: int) -> datetime:
    return datetime.fromtimestamp(int(now_ms) / 1000, tz=UTC)


def to_pht(now_utc: datetime) -> datetime:
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=UTC)
    return now_utc.astimezone(PHT)


def session_state(now_utc: datetime | int) -> SessionState:
    """Evaluate the session guard. Accepts aware UTC datetime or epoch milliseconds."""
    if isinstance(now_utc, int):
        utc_dt = now_utc_from_ms(now_utc)
    else:
        utc_dt = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=UTC)
    pht = to_pht(utc_dt)
    pht_time = pht.timetz().replace(tzinfo=None)
    in_blackout = BLACKOUT_START <= pht_time < BLACKOUT_END
    in_wind_down = pht_time >= WIND_DOWN_START
    cancel_all_due = in_wind_down
    if in_blackout:
        return SessionState(
            now_pht=pht,
            in_blackout=True,
            in_wind_down=False,
            cancel_all_due=False,
            entries_allowed=False,
            reason="pht_blackout_00:00-05:30",
        )
    if in_wind_down:
        return SessionState(
            now_pht=pht,
            in_blackout=False,
            in_wind_down=True,
            cancel_all_due=cancel_all_due,
            entries_allowed=False,
            reason="pht_wind_down_23:59_cancel_all",
        )
    return SessionState(
        now_pht=pht,
        in_blackout=False,
        in_wind_down=False,
        cancel_all_due=False,
        entries_allowed=True,
        reason=None,
    )
