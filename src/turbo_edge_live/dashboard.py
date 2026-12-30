"""Read-only institutional command center dashboard for turbo-edge-live.

SECURITY: NEVER import dotenv, read .env, or touch credentials.
Opens SQLite only via analytics.open_readonly_connection (file:...?mode=ro).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

# Allow `streamlit run src/turbo_edge_live/dashboard.py` without an editable install.
_SRC_ROOT = Path(__file__).resolve().parents[1]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from turbo_edge_live.analytics import (  # noqa: E402
    ALLOWED_ASSETS,
    KILL_DISTANCE_MICRO,
    equity_curve_points,
    load_snapshot,
)
from turbo_edge_live.money import format_usdc, micro_to_usd  # noqa: E402

MANILA_TZ = ZoneInfo("Asia/Manila")
DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "live_edge.db"
PALETTE = {
    "bg": "#060A12",
    "card": "#0D1422",
    "card_alt": "#111A2C",
    "border": "#1C2940",
    "cyan": "#00E5FF",
    "amber": "#FFB800",
    "green": "#00E68A",
    "crimson": "#FF4560",
    "violet": "#8A7CFF",
    "muted": "#8B9BB4",
    "text": "#E6EDF7",
    "grid": "#182336",
}


def _fragment(*, run_every: int = 2):
    fn = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None)
    if fn is None:
        def _identity(f):
            return f

        return _identity
    return fn(run_every=run_every)


def _db_path() -> Path:
    raw = os.environ.get("TURBO_EDGE_LIVE_DB_PATH")
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_DB_PATH


def _fmt_micro(micro: int | None) -> str:
    if micro is None:
        return "—"
    return format_usdc(int(micro))


def _fmt_pnl_micro(micro: int | None) -> str:
    if micro is None:
        return "—"
    sign = "+" if micro > 0 else ""
    return f"{sign}{format_usdc(int(micro))}"


def _fmt_pht(ts_ms: Any) -> str:
    if ts_ms is None or ts_ms == "":
        return "—"
    try:
        ms = int(ts_ms)
        if ms <= 0:
            return "—"
        return datetime.fromtimestamp(ms / 1000, tz=UTC).astimezone(MANILA_TZ).strftime(
            "%m-%d %H:%M:%S"
        )
    except Exception:
        return "—"


def _safe_get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return default


def json_dumps_safe(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        return str(value)


def _age_text(age_ms: int | None) -> str:
    if age_ms is None:
        return "n/a"
    if age_ms < 1000:
        return f"{age_ms}ms"
    secs = age_ms / 1000
    if secs < 60:
        return f"{secs:.1f}s"
    return f"{int(secs // 60)}m {int(secs % 60)}s"


def _df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _inject_css() -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: radial-gradient(circle at top right, #0D1628 0%, {PALETTE['bg']} 45%);
            color: {PALETTE['text']};
        }}
        header[data-testid="stHeader"] {{ background: transparent; }}
        .block-container {{ padding-top: 3.75rem !important; padding-bottom: 1.5rem; max-width: 1640px; }}
        [data-testid="stMetric"] {{
            background: {PALETTE['card']};
            border: 1px solid {PALETTE['border']};
            border-radius: 12px;
            padding: 12px 14px;
        }}
        [data-testid="stMetricValue"] {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 1.45rem;
            color: {PALETTE['text']};
        }}
        [data-testid="stMetricLabel"] {{ color: {PALETTE['muted']}; font-size: 0.8rem; }}
        .live-badge {{
            display: inline-block;
            padding: 9px 14px;
            border-radius: 9px;
            font-weight: 800;
            letter-spacing: 0.08em;
            color: #090D14;
            background: linear-gradient(135deg, {PALETTE['amber']} 0%, #FFD45A 100%);
            box-shadow: 0 0 20px rgba(255,184,0,0.35);
            border: 1px solid #FFE082;
        }}
        .status-pill {{
            display:inline-block; padding:5px 10px; border-radius:999px;
            font-size:0.78rem; font-weight:700; margin:2px 6px 4px 0;
            border:1px solid {PALETTE['border']}; background:{PALETTE['card_alt']};
        }}
        .gate-badge {{
            display:inline-block; padding:3px 9px; border-radius:6px;
            font-size:0.74rem; font-weight:800; letter-spacing:0.04em;
            border:1px solid {PALETTE['border']};
        }}
        .gate-ok {{ background: rgba(0,230,138,0.14); color: {PALETTE['green']}; border-color: rgba(0,230,138,0.4); }}
        .gate-warn {{ background: rgba(255,184,0,0.14); color: {PALETTE['amber']}; border-color: rgba(255,184,0,0.4); }}
        .gate-bad {{ background: rgba(255,69,96,0.14); color: {PALETTE['crimson']}; border-color: rgba(255,69,96,0.4); }}
        .gate-cyan {{ background: rgba(0,229,255,0.12); color: {PALETTE['cyan']}; border-color: rgba(0,229,255,0.35); }}
        .gate-muted {{ background: rgba(139,155,180,0.12); color: {PALETTE['muted']}; }}
        .ok {{ color: {PALETTE['green']}; }}
        .warn {{ color: {PALETTE['amber']}; }}
        .bad {{ color: {PALETTE['crimson']}; }}
        .cyan {{ color: {PALETTE['cyan']}; }}
        .muted {{ color: {PALETTE['muted']}; }}
        .panel {{
            background: {PALETTE['card']};
            border: 1px solid {PALETTE['border']};
            border-radius: 12px;
            padding: 12px 14px;
            margin-bottom: 10px;
        }}
        .radar-card {{
            background: {PALETTE['card']};
            border: 1px solid {PALETTE['border']};
            border-radius: 12px;
            padding: 14px 15px;
            margin-bottom: 10px;
        }}
        .radar-row {{
            display: flex; justify-content: space-between; align-items: baseline;
            padding: 4px 0; border-bottom: 1px solid rgba(28,41,64,0.65);
            font-size: 0.86rem;
        }}
        .radar-row:last-child {{ border-bottom: none; }}
        .runway-track {{
            width: 100%; height: 10px; border-radius: 999px;
            background: #141E30; border: 1px solid {PALETTE['border']};
            overflow: hidden; margin-top: 6px;
        }}
        .runway-fill {{ height: 100%; border-radius: 999px; }}
        .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }}
        .small {{ font-size: 0.8rem; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _status_pill(label: str, value: str, tone: str = "muted") -> str:
    cls = {"ok": "ok", "warn": "warn", "bad": "bad", "cyan": "cyan"}.get(tone, "muted")
    return f"<span class='status-pill'><span class='muted'>{label}</span> <span class='{cls} mono'>{value}</span></span>"


def _gate_badge(text: str, tone: str = "muted") -> str:
    cls = {
        "ok": "gate-ok",
        "warn": "gate-warn",
        "bad": "gate-bad",
        "cyan": "gate-cyan",
    }.get(tone, "gate-muted")
    return f"<span class='gate-badge {cls} mono'>{text}</span>"


def _plotly_dark(fig: go.Figure, *, height: int = 310) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=PALETTE["card"],
        plot_bgcolor=PALETTE["card"],
        font=dict(
            color=PALETTE["text"],
            family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
            size=11,
        ),
        margin=dict(l=16, r=16, t=34, b=18),
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_xaxes(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"])
    fig.update_yaxes(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"])
    return fig


def render_command_bar(snap: dict[str, Any]) -> None:
    now = datetime.fromtimestamp(int(snap["now_ms"]) / 1000, tz=UTC)
    session = _safe_get(snap, "session", {})
    heartbeat = _safe_get(snap, "heartbeat", {})
    health = _safe_get(snap, "engine_health", {})
    risk = _safe_get(snap, "risk")

    db_ok = bool(snap.get("db_connected")) and not snap.get("db_error")
    eng_status = str(health.get("status", "DB_ONLY" if db_ok else "OFFLINE"))
    if eng_status == "RUNNING":
        engine_tone, engine_text = "ok", f"LIVE ({_age_text(health.get('age_ms'))})"
    elif eng_status == "STOPPED":
        engine_tone, engine_text = "warn", "STOPPED"
    elif eng_status == "STALE":
        engine_tone, engine_text = "bad", f"STALE ({_age_text(health.get('age_ms'))})"
    elif db_ok:
        engine_tone, engine_text = "cyan", "DB ONLY"
    else:
        engine_tone, engine_text = "warn", "WAITING"

    hb_age = heartbeat.get("age_ms")
    hb_status = str(heartbeat.get("status", "NO_DATA"))
    if hb_status == "HEALTHY":
        hb_tone, hb_label = "ok", "ARMED"
    elif hb_status == "STALE":
        hb_tone, hb_label = "bad", "STALE"
    else:
        hb_tone, hb_label = "warn", "NO DATA"

    kill_latched = bool(_safe_get(risk or {}, "killswitch_latched", False))
    risk_tone, risk_text = ("bad", "LATCHED") if kill_latched else ("ok", "CLEAR")

    bin_age = health.get("binance_age_ms")
    poly_age = health.get("polymarket_age_ms")
    rpc_age = health.get("rpc_age_ms")
    bin_tone = "ok" if bin_age is not None and bin_age <= 5_000 else ("bad" if bin_age is not None else "muted")
    poly_tone = "ok" if poly_age is not None and poly_age <= 15_000 else ("bad" if poly_age is not None else "muted")
    rpc_tone = "ok" if health.get("rpc_ok") else ("warn" if rpc_age is not None else "muted")

    session_active = bool(session.get("is_active"))
    session_tone = "ok" if session_active else "warn"
    session_text = str(session.get("status", "UNKNOWN"))

    cols = st.columns([1.35, 4.65])
    with cols[0]:
        st.markdown("<div class='live-badge'>LIVE REAL MONEY</div>", unsafe_allow_html=True)
        st.caption("turbo-edge-live // quant command center")
    with cols[1]:
        pills = "".join(
            [
                _status_pill("ENGINE", engine_text, engine_tone),
                _status_pill("KILL SWITCH", risk_text, risk_tone),
                _status_pill("HEARTBEAT", f"{hb_label} ({_age_text(hb_age)})", hb_tone),
                _status_pill("DEAD MAN 10s", "OK" if hb_tone == "ok" else "CHECK", hb_tone),
                _status_pill("BINANCE WS", _age_text(bin_age) if bin_age is not None else "WAITING", bin_tone),
                _status_pill("POLY CLOB", _age_text(poly_age) if poly_age is not None else "WAITING", poly_tone),
                _status_pill("POLYGON RPC", _age_text(rpc_age) if rpc_age is not None else "WAITING", rpc_tone),
                _status_pill("SESSION", f"{session_text} {session.get('countdown', '')}", session_tone),
            ]
        )
        rules = (
            "RULES: BTC/DOGE/XRP/SOL · 5 sh · Post-Only · Edge ≥ 8.0¢ · Strike ≥ 12 bps · "
            "Vol ≥ 4 bps/m (1.05×) · Adverse ≥ 2.5 bps · TTL 6s"
        )
        st.markdown(
            f"<div class='panel'>{pills}"
            f"<div class='small muted mono' style='margin-top:6px;'>UTC {now.strftime('%Y-%m-%d %H:%M:%S')} | "
            f"{session.get('now_text', '')} | {rules}</div></div>",
            unsafe_allow_html=True,
        )

    if kill_latched:
        st.error(f"KILL SWITCH LATCHED: {_safe_get(risk, 'killswitch_reason', 'unknown reason')}")
    if snap.get("db_error"):
        st.warning(f"DB status: {snap['db_error']}")


def render_kpis(snap: dict[str, Any]) -> None:
    risk = snap.get("risk") or {}
    funnel = snap.get("funnel") or {}
    total = snap.get("total_live_equity_micro")
    spendable = snap.get("spendable_pusd_micro")
    collateral = int(snap.get("open_order_collateral_micro") or 0)
    active_cost = int(snap.get("active_position_cost_micro") or 0)
    unredeemed = int(snap.get("unredeemed_winning_payouts_micro") or 0)

    hwm = risk.get("high_water_mark_micro")
    floor = risk.get("kill_floor_micro")
    total_delta = None
    if total is not None and isinstance(hwm, int) and hwm > 0:
        pnl_delta = total - hwm
        pnl_pct = (pnl_delta / hwm) * 100.0
        total_delta = f"{_fmt_pnl_micro(pnl_delta)} ({pnl_pct:+.2f}% vs HWM)"

    realized_pnl = int(funnel.get("total_realized_pnl_micro") or 0)
    wins = int(funnel.get("wins") or 0)
    losses = int(funnel.get("losses") or 0)
    wr = funnel.get("win_rate_pct")
    pnl_sub = f"{wins}W-{losses}L ({wr:.0f}%)" if isinstance(wr, (int, float)) else "0 settled"

    cols = st.columns(6)
    cols[0].metric("Spendable pUSD", _fmt_micro(spendable))
    cols[1].metric("Open Collateral", _fmt_micro(collateral))
    cols[2].metric("Active Position", _fmt_micro(active_cost))
    cols[3].metric("Unredeemed Wins", _fmt_micro(unredeemed))
    cols[4].metric("Total Live Equity", _fmt_micro(total), delta=total_delta)
    cols[5].metric("Realized PnL", _fmt_pnl_micro(realized_pnl), delta=pnl_sub, delta_color="off")

    # Kill-floor safety runway visual
    buf_micro = (total - floor) if (total is not None and isinstance(floor, int)) else None
    runway_pct = (
        max(0.0, min(100.0, (buf_micro / KILL_DISTANCE_MICRO) * 100.0))
        if buf_micro is not None
        else 0.0
    )
    bar_color = (
        PALETTE["green"]
        if runway_pct >= 55
        else (PALETTE["amber"] if runway_pct >= 25 else PALETTE["crimson"])
    )
    st.markdown(
        f"""
        <div class='panel' style='padding:10px 14px;'>
          <div style='display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px;' class='small mono'>
            <span><span class='muted'>HWM:</span> <b>{_fmt_micro(hwm)}</b></span>
            <span><span class='muted'>Kill Floor:</span> <b class='bad'>{_fmt_micro(floor)}</b></span>
            <span><span class='muted'>Buffer Above Floor:</span> <b style='color:{bar_color}'>{_fmt_micro(buf_micro)} ({runway_pct:.1f}%)</b></span>
            <span><span class='muted'>Kill Distance:</span> {_fmt_micro(KILL_DISTANCE_MICRO)}</span>
          </div>
          <div class='runway-track'>
            <div class='runway-fill' style='width:{runway_pct:.1f}%;background:{bar_color};'></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_equity_and_collateral(snap: dict[str, Any]) -> None:
    settlements = snap.get("settlements", [])
    risk = snap.get("risk") or {}
    start_eq = snap.get("starting_equity_micro")
    if start_eq is None and risk:
        start_eq = int(risk.get("high_water_mark_micro", 0))
    points = equity_curve_points(settlements, starting_equity_micro=start_eq)

    now_ms = int(snap["now_ms"])
    if points and start_eq is not None:
        first_ts = int(snap.get("starting_equity_ts_ms") or (points[0]["ts_ms"] - 900_000))
        if first_ts >= points[0]["ts_ms"]:
            first_ts = points[0]["ts_ms"] - 900_000
        start_usd = float(micro_to_usd(start_eq))
        points.insert(
            0,
            {
                "ts_ms": first_ts,
                "equity_usd": start_usd,
                "hwm_usd": start_usd,
                "kill_floor_usd": float(micro_to_usd(start_eq - KILL_DISTANCE_MICRO)),
            },
        )
        live_total = snap.get("total_live_equity_micro")
        if live_total is not None and now_ms > points[-1]["ts_ms"]:
            hwm_now = int(risk.get("high_water_mark_micro", start_eq)) if risk else start_eq
            floor_now = int(risk.get("kill_floor_micro", hwm_now - KILL_DISTANCE_MICRO)) if risk else (hwm_now - KILL_DISTANCE_MICRO)
            points.append(
                {
                    "ts_ms": now_ms,
                    "equity_usd": float(micro_to_usd(live_total)),
                    "hwm_usd": float(micro_to_usd(hwm_now)),
                    "kill_floor_usd": float(micro_to_usd(floor_now)),
                }
            )
    elif not points and risk:
        hwm = int(risk.get("high_water_mark_micro", 0))
        floor = int(risk.get("kill_floor_micro", hwm - KILL_DISTANCE_MICRO))
        eq_now = int(snap.get("total_live_equity_micro") or hwm)
        points = [
            {
                "ts_ms": now_ms - 900_000,
                "equity_usd": float(micro_to_usd(hwm)),
                "hwm_usd": float(micro_to_usd(hwm)),
                "kill_floor_usd": float(micro_to_usd(floor)),
            },
            {
                "ts_ms": now_ms,
                "equity_usd": float(micro_to_usd(eq_now)),
                "hwm_usd": float(micro_to_usd(hwm)),
                "kill_floor_usd": float(micro_to_usd(floor)),
            },
        ]

    left, mid, right = st.columns([2.2, 1.3, 1.5])
    with left:
        st.markdown("#### Equity Curve / HWM / Kill-Floor")
        if not points:
            st.info("No equity history yet.")
        else:
            df = pd.DataFrame(points)
            df["time"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True).dt.tz_convert("Asia/Manila")
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df["time"],
                    y=df["kill_floor_usd"],
                    mode="lines",
                    name="Kill Floor",
                    line=dict(color=PALETTE["crimson"], width=2, dash="dash"),
                    fill="tozeroy",
                    fillcolor="rgba(255,69,96,0.06)",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=df["time"],
                    y=df["hwm_usd"],
                    mode="lines",
                    name="HWM",
                    line=dict(color=PALETTE["green"], width=2),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=df["time"],
                    y=df["equity_usd"],
                    mode="lines+markers",
                    name="Live Equity",
                    line=dict(color=PALETTE["cyan"], width=2.5),
                    marker=dict(size=6),
                )
            )
            y_min = max(0.0, float(df["kill_floor_usd"].min()) - 2.0)
            y_max = float(max(df["hwm_usd"].max(), df["equity_usd"].max())) + 2.0
            fig.update_yaxes(title="USD", range=[y_min, y_max])
            fig.update_xaxes(title="PHT")
            st.plotly_chart(_plotly_dark(fig, height=300), width="stretch")

    with mid:
        st.markdown("#### Capital Buckets")
        buckets = {
            "Spendable": float(micro_to_usd(int(snap.get("spendable_pusd_micro") or 0))),
            "Open Orders": float(micro_to_usd(int(snap.get("open_order_collateral_micro") or 0))),
            "Active Pos": float(micro_to_usd(int(snap.get("active_position_cost_micro") or 0))),
            "Unredeemed": float(micro_to_usd(int(snap.get("unredeemed_winning_payouts_micro") or 0))),
        }
        fig = go.Figure(
            go.Bar(
                x=list(buckets.values()),
                y=list(buckets.keys()),
                orientation="h",
                marker_color=[PALETTE["cyan"], PALETTE["amber"], PALETTE["green"], PALETTE["violet"]],
                text=[f"${v:.2f}" for v in buckets.values()],
                textposition="auto",
            )
        )
        fig.update_xaxes(title="USD")
        st.plotly_chart(_plotly_dark(fig, height=300), width="stretch")

    with right:
        st.markdown("#### Hourly Realized PnL (PHT)")
        if settlements:
            sdf = pd.DataFrame(settlements)
            sdf["ts"] = pd.to_datetime(
                sdf["settled_ts_ms"].astype("int64"), unit="ms", utc=True
            ).dt.tz_convert("Asia/Manila")
            sdf["hour"] = sdf["ts"].dt.strftime("%m-%d %H:00")
            sdf["pnl_usd"] = sdf["realized_pnl_micro"].astype("int64") / 1_000_000
            hourly = sdf.groupby("hour", as_index=False)["pnl_usd"].sum()
            colors = [PALETTE["green"] if v >= 0 else PALETTE["crimson"] for v in hourly["pnl_usd"]]
            fig = go.Figure(
                go.Bar(
                    x=hourly["hour"],
                    y=hourly["pnl_usd"],
                    marker_color=colors,
                    text=[f"{v:+.2f}" for v in hourly["pnl_usd"]],
                    textposition="outside",
                )
            )
            fig.add_hline(y=0, line_color=PALETTE["muted"], line_width=1)
            fig.update_yaxes(title="USD")
            st.plotly_chart(_plotly_dark(fig, height=300), width="stretch")
        else:
            st.info("No hourly PnL bars yet — populates on first settlement.")

    rolling = snap.get("rolling_trade_metrics", [])
    st.markdown("#### Rolling Trade History (Moving PnL & Win Rate)")
    if rolling:
        rc1, rc2 = st.columns(2)
        rdf = pd.DataFrame(rolling)
        rdf["label"] = rdf["trade_num"].astype(str) + " " + rdf["asset"].astype(str)
        with rc1:
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    x=rdf["label"],
                    y=rdf["pnl_usd"],
                    name="Trade PnL",
                    marker_color=[
                        PALETTE["green"] if float(v) >= 0 else PALETTE["crimson"]
                        for v in rdf["pnl_usd"]
                    ],
                    opacity=0.35,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=rdf["label"],
                    y=rdf["cum_pnl_usd"],
                    name="Cum PnL",
                    line=dict(color=PALETTE["cyan"], width=2),
                )
            )
            if "ma5_pnl_usd" in rdf.columns:
                fig.add_trace(
                    go.Scatter(
                        x=rdf["label"],
                        y=rdf["ma5_pnl_usd"],
                        name="MA5 PnL/trade",
                        line=dict(color=PALETTE["amber"], width=2, dash="dot"),
                    )
                )
            if "ma10_pnl_usd" in rdf.columns:
                fig.add_trace(
                    go.Scatter(
                        x=rdf["label"],
                        y=rdf["ma10_pnl_usd"],
                        name="MA10 PnL/trade",
                        line=dict(color=PALETTE["violet"], width=2, dash="dash"),
                    )
                )
            fig.add_hline(y=0, line_color=PALETTE["muted"], line_width=1)
            fig.update_yaxes(title="USD")
            st.plotly_chart(_plotly_dark(fig, height=320), width="stretch", key="rolling_pnl_chart")
        with rc2:
            fig = go.Figure()
            if "wr5_pct" in rdf.columns:
                fig.add_trace(
                    go.Scatter(
                        x=rdf["label"],
                        y=rdf["wr5_pct"],
                        name="Rolling WR (5)",
                        line=dict(color=PALETTE["green"], width=2),
                    )
                )
            if "wr10_pct" in rdf.columns:
                fig.add_trace(
                    go.Scatter(
                        x=rdf["label"],
                        y=rdf["wr10_pct"],
                        name="Rolling WR (10)",
                        line=dict(color=PALETTE["amber"], width=2, dash="dot"),
                    )
                )
            fig.add_hline(y=50, line_color=PALETTE["muted"], line_width=1, line_dash="dot")
            fig.update_yaxes(title="Win Rate %", range=[0, 100])
            st.plotly_chart(_plotly_dark(fig, height=320), width="stretch", key="rolling_wr_chart")
    else:
        st.info("No settled trades yet — rolling history populates after first settlement.")


def _gate_tone(gate: str) -> str:
    if gate in ("SIGNAL_LIVE", "QUOTING"):
        return "ok"
    if gate in ("KILL_SWITCH", "FLAT_STRIKE", "SPOT_BOOK_MISMATCH", "CROSS_BOOK_BLOCK"):
        return "bad"
    if gate in ("EDGE_LOW", "IN_POSITION", "PRE_WINDOW", "SESSION_PAUSED", "SPREAD_TIGHT"):
        return "warn"
    if gate in ("DB_ONLY", "NO_WINDOW", "STAGE_CLOSED"):
        return "cyan"
    return "muted"


def render_radar(snap: dict[str, Any]) -> None:
    window = snap.get("window", {})
    health = snap.get("engine_health", {})
    st.markdown("### 4-Asset Sniper Radar (BTC / DOGE / XRP / SOL)")
    top = st.columns([1.1, 1.1, 1.0, 2.8])
    top[0].metric("15m Countdown", str(window.get("remaining_mmss", "--:--")))
    top[1].metric("Stage Early (15s–450s)", str(window.get("stage_label", "UNKNOWN")))
    top[2].metric(
        "Exposure Slots",
        f"{health.get('slots_used', 0)} / {health.get('slots_max', 3)}",
    )
    with top[3]:
        st.progress(
            float(window.get("stage_early_progress") or 0.0),
            text=f"Stage-early window ({window.get('stage_start_s')}s–{window.get('stage_end_s')}s)",
        )
        st.progress(float(window.get("window_progress") or 0.0), text="Full 15m window progress")

    radar = snap.get("radar", {})
    cols = st.columns(len(ALLOWED_ASSETS))
    for idx, asset in enumerate(ALLOWED_ASSETS):
        card = _safe_get(radar, asset, {})
        with cols[idx]:
            gate = str(card.get("gate_status") or "DB_ONLY")
            gate_detail = str(card.get("gate_detail") or "")
            side = card.get("side")
            side_tag = f" · {side.upper()}" if side else ""
            live_dot = "<span class='ok'>●</span> " if card.get("is_live") else "<span class='muted'>○</span> "

            spot = card.get("spot_mid")
            s0 = card.get("s0")
            move_bps = card.get("move_bps")
            flat = card.get("flat_strike_blocked")
            flat_bps = float(card.get("flat_strike_threshold_bps") or 12.0)
            sigma_bps = card.get("sigma_1m_bps")
            sigma_floor = float(card.get("sigma_floor_bps") or 10.0)
            best_bid = card.get("best_bid")
            best_ask = card.get("best_ask")
            opp_ask = card.get("opp_ask")
            spread = card.get("spread")
            p_model = card.get("p_model")
            z_score = card.get("z_score")
            limit = card.get("limit_price")
            edge_cents = card.get("net_edge_cents")
            edge_thresh = float(card.get("edge_threshold_cents") or 8.0)
            adverse_thresh = float(card.get("adverse_threshold_bps") or 2.5)
            ttl_sec = round(float(card.get("ttl_ms") or 6_000) / 1000.0)
            adverse = card.get("adverse_tripped")
            adverse_bps = card.get("adverse_bps")
            ttl_remaining = card.get("ttl_remaining_ms")
            status = str(card.get("order_status") or "NO_ORDER")

            move_html = (
                f"<span class='{'bad' if flat else 'ok'}'>{move_bps:.2f} bps ({'<' if flat else '≥'}{flat_bps:g})</span>"
                if isinstance(move_bps, (int, float))
                else "<span class='muted'>—</span>"
            )
            vol_html = (
                f"<span class='{'ok' if sigma_bps >= sigma_floor else 'warn'}'>{sigma_bps:.1f} bps/m (floor {sigma_floor:g})</span>"
                if isinstance(sigma_bps, (int, float))
                else "<span class='muted'>—</span>"
            )
            book_html = (
                f"{best_bid:.2f} / {best_ask:.2f} (sprd {spread:.2f})"
                if isinstance(best_bid, (int, float))
                and isinstance(best_ask, (int, float))
                and isinstance(spread, (int, float))
                else "<span class='muted'>—</span>"
            )
            opp_html = f"{opp_ask:.2f}" if isinstance(opp_ask, (int, float)) else "—"
            model_html = (
                f"{p_model:.4f} (z={z_score:+.2f})"
                if isinstance(p_model, (int, float)) and isinstance(z_score, (int, float))
                else (f"{p_model:.4f}" if isinstance(p_model, (int, float)) else "—")
            )
            edge_ok = isinstance(edge_cents, (int, float)) and edge_cents >= edge_thresh
            edge_html = (
                f"<span class='{'ok' if edge_ok else 'warn'}'><b>{edge_cents:+.2f}¢</b> (min {edge_thresh:.1f}¢)</span>"
                if isinstance(edge_cents, (int, float))
                else f"<span class='muted'>— (min {edge_thresh:.1f}¢)</span>"
            )
            ttl_html = (
                f"<span class='cyan'>{ttl_remaining / 1000:.1f}s / {ttl_sec}s</span>"
                if isinstance(ttl_remaining, (int, float))
                else f"<span class='muted'>idle ({ttl_sec}s TTL)</span>"
            )
            adv_html = (
                f"<span class='{'bad' if adverse else 'ok'}'>{adverse_bps:+.2f} bps (trip ≥{adverse_thresh:.1f})</span>"
                if isinstance(adverse_bps, (int, float))
                else f"<span class='muted'>— (trip ≥{adverse_thresh:.1f} bps)</span>"
            )

            st.markdown(
                f"""
                <div class='radar-card'>
                  <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;'>
                    <span class='cyan mono' style='font-size:1.15rem;font-weight:800;'>{live_dot}{asset}{side_tag}</span>
                    {_gate_badge(gate, _gate_tone(gate))}
                  </div>
                  <div class='small muted mono' style='margin-bottom:8px;'>{gate_detail}</div>
                  <div class='radar-row'><span class='muted'>Spot / S₀</span><span class='mono'>{spot or '—'} / {s0 or '—'}</span></div>
                  <div class='radar-row'><span class='muted'>Strike Move</span><span class='mono'>{move_html}</span></div>
                  <div class='radar-row'><span class='muted'>Vol (σ₁ₘ)</span><span class='mono'>{vol_html}</span></div>
                  <div class='radar-row'><span class='muted'>Book Bid/Ask</span><span class='mono'>{book_html}</span></div>
                  <div class='radar-row'><span class='muted'>Opp Ask / Target Bid</span><span class='mono'>{opp_html} / {limit or '—'}</span></div>
                  <div class='radar-row'><span class='muted'>p_model (z)</span><span class='mono'>{model_html}</span></div>
                  <div class='radar-row'><span class='muted'>Net Edge</span><span class='mono'>{edge_html}</span></div>
                  <div class='radar-row'><span class='muted'>Quote / TTL</span><span class='mono'>{status} · {ttl_html}</span></div>
                  <div class='radar-row'><span class='muted'>Adverse Drift</span><span class='mono'>{adv_html}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_tabs(snap: dict[str, Any]) -> None:
    tabs = st.tabs(
        [
            "Edge & Toxic-Flow Markouts",
            "Execution Funnel, Orders & Redemptions",
            "Live Trade Tape & CSV Export",
            "Trade & Strategy History",
            "Risk, Heartbeat & Audit Stream",
        ]
    )

    # TAB 1: Edge, Expectancy & Toxic-Flow Markouts
    with tabs[0]:
        tf = snap.get("toxic_flow") or {}
        funnel = snap.get("funnel") or {}
        tone = str(tf.get("tone", "cyan"))
        st.markdown(
            f"<div class='panel' style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;'>"
            f"<div>{_gate_badge(str(tf.get('status', 'CALIBRATING')), tone)} "
            f"<span class='mono' style='margin-left:8px;'><b>{tf.get('headline', '')}</b></span>"
            f"<div class='small muted' style='margin-top:4px;'>{tf.get('detail', '')}</div></div></div>",
            unsafe_allow_html=True,
        )

        pf = funnel.get("profit_factor")
        pf_text = "∞" if isinstance(pf, float) and math.isinf(pf) else (f"{pf:.2f}" if isinstance(pf, (int, float)) else "—")
        roi = funnel.get("roi_pct")
        k = st.columns(4)
        k[0].metric("Expectancy / Window", _fmt_pnl_micro(funnel.get("expectancy_micro")))
        k[1].metric("Profit Factor", pf_text)
        k[2].metric("Settled ROI", f"{roi:+.2f}%" if isinstance(roi, (int, float)) else "—")
        k[3].metric(
            "Fill Rate",
            f"{funnel['fill_rate_pct']:.1f}%"
            if isinstance(funnel.get("fill_rate_pct"), (int, float))
            else "—",
        )

        st.markdown("#### Per-Asset Performance Scorecard (BTC / DOGE / XRP / SOL)")
        stats_df = _df(snap.get("asset_stats", []))
        if stats_df.empty:
            st.info("No trade stats yet.")
        else:
            view = stats_df.copy()
            for col in ["gross_notional_micro", "settled_cost_micro", "realized_pnl_micro", "expectancy_micro", "net_pnl_micro"]:
                if col in view.columns:
                    view[col.replace("_micro", "_usd")] = view[col].map(
                        lambda v: round(float(micro_to_usd(int(v))), 4) if pd.notna(v) else None
                    )
            show_cols = [
                c
                for c in [
                    "asset",
                    "orders",
                    "trades",
                    "settled_windows",
                    "wins",
                    "losses",
                    "win_rate_pct",
                    "gross_notional_usd",
                    "net_pnl_usd",
                    "expectancy_usd",
                    "roi_pct",
                    "avg_markout_10s_cents",
                    "avg_markout_30s_cents",
                ]
                if c in view.columns
            ]
            st.dataframe(view[show_cols], width="stretch", hide_index=True)

        st.markdown("#### Post-Fill Markouts (+10s / +30s)")
        markout = snap.get("markout", {})
        c1, c2 = st.columns(2)
        for col, horizon in [(c1, "10s"), (c2, "30s")]:
            m = _safe_get(markout, horizon, {})
            with col:
                avg = m.get("avg_cents")
                med = m.get("median_cents")
                pos = m.get("positive_rate")
                st.markdown(
                    f"**+{horizon} Markout** — Samples: `{m.get('count', 0)}` · "
                    f"Avg: `{f'{avg:+.2f}¢' if isinstance(avg, (int, float)) else '—'}` · "
                    f"Med: `{f'{med:+.2f}¢' if isinstance(med, (int, float)) else '—'}` · "
                    f"Pos: `{f'{pos:.1f}%' if isinstance(pos, (int, float)) else '—'}`"
                )
                by_asset = _safe_get(m, "by_asset", {})
                rows = [
                    {
                        "asset": asset,
                        "samples": _safe_get(by_asset, asset, {}).get("count", 0),
                        "avg_cents": _safe_get(by_asset, asset, {}).get("avg_cents"),
                        "positive_rate_pct": _safe_get(by_asset, asset, {}).get("positive_rate"),
                    }
                    for asset in ALLOWED_ASSETS
                ]
                st.dataframe(_df(rows), width="stretch", hide_index=True)

        fills = snap.get("fills", [])
        fills_df = _df(fills)
        if fills_df.empty:
            st.info("No fills recorded yet — markout scatter populates after first fill.")
        else:
            chart_rows = []
            for f in fills:
                price = f.get("price")
                for h in ("10s", "30s"):
                    mid = f.get(f"markout_{h}_mid")
                    if price is None or mid is None:
                        continue
                    try:
                        delta = (float(mid) - float(price)) * 100.0
                    except Exception:
                        continue
                    chart_rows.append(
                        {
                            "filled_ts_ms": f.get("filled_ts_ms"),
                            "asset": f.get("asset"),
                            "horizon": h,
                            "delta_cents": delta,
                        }
                    )
            cdf = _df(chart_rows)
            if not cdf.empty:
                cdf["time"] = pd.to_datetime(
                    cdf["filled_ts_ms"], unit="ms", utc=True
                ).dt.tz_convert("Asia/Manila")
                fig = go.Figure()
                for horizon, color in [("10s", PALETTE["cyan"]), ("30s", PALETTE["amber"])]:
                    sub = cdf[cdf["horizon"] == horizon]
                    if not sub.empty:
                        fig.add_trace(
                            go.Scatter(
                                x=sub["time"],
                                y=sub["delta_cents"],
                                mode="markers+lines",
                                name=f"+{horizon} markout (¢)",
                                line=dict(color=color, width=2),
                                marker=dict(size=7),
                            )
                        )
                fig.add_hline(y=0, line_color=PALETTE["crimson"], line_dash="dot", line_width=1)
                fig.update_yaxes(title="Delta (cents)")
                st.plotly_chart(_plotly_dark(fig, height=290), width="stretch")

            show = fills_df.copy()
            if "filled_ts_ms" in show.columns:
                show["time_pht"] = show["filled_ts_ms"].map(_fmt_pht)
            for col in ["price", "shares", "markout_10s_mid", "markout_30s_mid"]:
                if col in show.columns:
                    show[col] = show[col].astype(str)
            keep = [
                c
                for c in [
                    "time_pht",
                    "asset",
                    "side",
                    "price",
                    "shares",
                    "markout_10s_mid",
                    "markout_30s_mid",
                    "order_id",
                ]
                if c in show.columns
            ]
            st.dataframe(show[keep], width="stretch", hide_index=True)

    # TAB 2: Execution Funnel, Orders & Redemptions
    with tabs[1]:
        funnel = snap.get("funnel") or {}
        fc = st.columns(5)
        fc[0].metric("Orders Placed", int(funnel.get("orders_placed") or 0))
        fc[1].metric("Filled", int(funnel.get("orders_filled") or 0))
        fc[2].metric("Canceled", int(funnel.get("orders_canceled") or 0))
        fc[3].metric("Rejected", int(funnel.get("orders_rejected") or 0))
        fc[4].metric(
            "Freshness Aborts",
            int(funnel.get("freshness_aborts") or 0),
            help="Pre-submit aborts triggered when spot/book moved adversely during preflight.",
        )

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("#### Cancel / Reject Reason Breakdown")
            reasons = _df(snap.get("cancel_breakdown", []))
            if reasons.empty:
                st.info("No cancel/reject reasons recorded yet.")
            else:
                fig = go.Figure(
                    go.Bar(
                        x=reasons["count"],
                        y=reasons["reason"],
                        orientation="h",
                        marker_color=PALETTE["amber"],
                        text=reasons["count"],
                        textposition="auto",
                    )
                )
                fig.update_xaxes(title="Count")
                st.plotly_chart(_plotly_dark(fig, height=260), width="stretch")

        with c_right:
            st.markdown("#### Active Resting Orders & Open Positions")
            working = _df(snap.get("working_orders", []))
            if working.empty:
                st.info("No active working orders.")
            else:
                show = working.copy()
                if "placed_ts_ms" in show.columns:
                    show["time_pht"] = show["placed_ts_ms"].map(_fmt_pht)
                for col in ["limit_price", "filled_shares"]:
                    if col in show.columns:
                        show[col] = show[col].astype(str)
                keep = [
                    c
                    for c in ["time_pht", "asset", "side", "status", "limit_price", "shares", "filled_shares", "window_id"]
                    if c in show.columns
                ]
                st.dataframe(show[keep], width="stretch", hide_index=True)

            positions = _df(snap.get("positions", []))
            if not positions.empty:
                pshow = positions.copy()
                if "opened_ts_ms" in pshow.columns:
                    pshow["opened_pht"] = pshow["opened_ts_ms"].map(_fmt_pht)
                if "cost_micro" in pshow.columns:
                    pshow["cost_usd"] = pshow["cost_micro"].map(lambda v: round(float(micro_to_usd(int(v))), 4))
                keep_p = [c for c in ["opened_pht", "asset", "side", "shares", "cost_usd", "window_id"] if c in pshow.columns]
                st.dataframe(pshow[keep_p], width="stretch", hide_index=True)

        st.markdown("#### On-Chain Redemption Status & History")
        redeems = _df(snap.get("redeem_history", []))
        if redeems.empty:
            st.info("No settlements or redemptions recorded yet.")
        else:
            show = redeems.copy()
            if "settled_ts_ms" in show.columns:
                show["settled_pht"] = show["settled_ts_ms"].map(_fmt_pht)
            if "redeemed_ts_ms" in show.columns:
                show["redeem_status"] = show.apply(
                    lambda r: "REDEEMED"
                    if pd.notna(r.get("redeemed_ts_ms"))
                    else ("LOST" if int(r.get("payout_micro") or 0) <= 0 else "PENDING"),
                    axis=1,
                )
            for col in ["payout_micro", "cost_micro", "realized_pnl_micro"]:
                if col in show.columns:
                    show[col.replace("_micro", "_usd")] = show[col].map(
                        lambda v: round(float(micro_to_usd(int(v))), 4) if pd.notna(v) else None
                    )
            keep = [
                c
                for c in [
                    "settled_pht",
                    "asset",
                    "strategy",
                    "winning_side",
                    "redeem_status",
                    "payout_usd",
                    "realized_pnl_usd",
                    "redeem_attempts",
                    "redeem_tx_hash",
                    "last_redeem_error",
                    "window_id",
                ]
                if c in show.columns
            ]
            st.dataframe(show[keep], width="stretch", hide_index=True)

    # TAB 3: Live Trade Tape & CSV Export
    with tabs[2]:
        st.markdown("#### Filterable Live Order & Trade Tape")
        tape = _df(snap.get("trade_tape", []))
        if tape.empty:
            st.info("No orders recorded yet.")
        else:
            fcols = st.columns([1.2, 1.2, 1.0, 1.6])
            asset_filter = fcols[0].multiselect("Asset", options=ALLOWED_ASSETS, default=list(ALLOWED_ASSETS))
            status_options = sorted(
                {str(x) for x in tape.get("status", pd.Series(dtype=str)).dropna().unique()}
            )
            status_filter = fcols[1].multiselect("Status", options=status_options, default=status_options)
            side_options = sorted(
                {str(x) for x in tape.get("side", pd.Series(dtype=str)).dropna().unique()}
            )
            side_filter = fcols[2].multiselect("Side", options=side_options, default=side_options)
            query_text = fcols[3].text_input("Search window / reason / id", value="")

            filtered = tape.copy()
            if isinstance(asset_filter, list) and asset_filter:
                filtered = filtered[filtered["asset"].isin(asset_filter)]
            if isinstance(status_filter, list) and status_filter:
                filtered = filtered[filtered["status"].astype(str).isin(status_filter)]
            if isinstance(side_filter, list) and side_filter:
                filtered = filtered[filtered["side"].astype(str).isin(side_filter)]
            if isinstance(query_text, str) and query_text.strip():
                q = query_text.strip().lower()
                mask = (
                    filtered["window_id"].astype(str).str.lower().str.contains(q, regex=False)
                    | filtered["order_id"].astype(str).str.lower().str.contains(q, regex=False)
                    | filtered["cancel_reason"].astype(str).str.lower().str.contains(q, regex=False)
                )
                filtered = filtered[mask]

            show = filtered.copy()
            if "placed_ts_ms" in show.columns:
                show["time_pht"] = show["placed_ts_ms"].map(_fmt_pht)
            for col in ["limit_price", "filled_shares"]:
                if col in show.columns:
                    show[col] = show[col].astype(str)
            keep = [
                c
                for c in [
                    "time_pht",
                    "asset",
                    "side",
                    "status",
                    "limit_price",
                    "shares",
                    "filled_shares",
                    "cancel_reason",
                    "reject_reason",
                    "window_id",
                    "order_id",
                ]
                if c in show.columns
            ]
            st.dataframe(show[keep], width="stretch", hide_index=True)

            dl = st.columns(2)
            dl[0].download_button(
                "Export Filtered Orders CSV",
                data=show[keep].to_csv(index=False),
                file_name="turbo_edge_orders.csv",
                mime="text/csv",
            )
            sdf = _df(snap.get("settlements", []))
            if not sdf.empty:
                dl[1].download_button(
                    "Export Settlements CSV",
                    data=sdf.to_csv(index=False),
                    file_name="turbo_edge_settlements.csv",
                    mime="text/csv",
                )

    # TAB 4: Trade & Strategy History
    with tabs[3]:
        hdr_l, hdr_r = st.columns([6, 1])
        with hdr_l:
            st.markdown("#### Trade & Strategy History")
        with hdr_r:
            if st.button("Refresh Now", key="refresh_now_history", use_container_width=True):
                _refresh_now()
        trades = snap.get("trade_history", [])
        tdf = _df(trades)
        if tdf.empty:
            st.info("No settled trades yet.")
        else:
            show = tdf.copy()
            show["time_pht"] = show["settled_ts_ms"].map(_fmt_pht)
            show["cost_usd"] = show["cost_micro"].map(lambda v: round(float(micro_to_usd(int(v))), 4))
            show["payout_usd"] = show["payout_micro"].map(lambda v: round(float(micro_to_usd(int(v))), 4))
            show["pnl_usd"] = show["realized_pnl_micro"].map(lambda v: round(float(micro_to_usd(int(v))), 4))
            show["redeem_status"] = show.apply(
                lambda r: "REDEEMED"
                if bool(r.get("redeemed"))
                else ("LOST" if int(r.get("payout_micro") or 0) <= 0 else "PENDING"),
                axis=1,
            )
            show["strategy"] = show["strategy"].fillna("unknown").astype(str)
            show["outcome"] = show["outcome"].fillna("FLAT").astype(str)
            show["asset"] = show["asset"].fillna("").astype(str)

            f1, f2, f3 = st.columns(3)
            coin = f1.selectbox("Coin", ["ALL", *ALLOWED_ASSETS], key="th_coin")
            strat_opts = ["ALL", *sorted(x for x in show["strategy"].unique() if x)]
            strategy = f2.selectbox("Strategy", strat_opts, key="th_strategy")
            outcome = f3.selectbox("Outcome", ["ALL", "WIN", "LOSS", "FLAT"], key="th_outcome")

            view = show.copy()
            if coin != "ALL":
                view = view[view["asset"] == coin]
            if strategy != "ALL":
                view = view[view["strategy"] == strategy]
            if outcome != "ALL":
                view = view[view["outcome"] == outcome]

            wins = int((view["outcome"] == "WIN").sum()) if not view.empty else 0
            losses = int((view["outcome"] == "LOSS").sum()) if not view.empty else 0
            net = float(view["pnl_usd"].sum()) if not view.empty else 0.0
            wr = (wins / (wins + losses) * 100.0) if (wins + losses) > 0 else 0.0
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Trades", len(view))
            p2.metric("W/L", f"{wins}/{losses}")
            p3.metric("Win Rate", f"{wr:.1f}%")
            p4.metric("Net PnL", f"{net:+.4f} USD")

            st.markdown("##### Per-Strategy W/L & Net PnL")
            strat_rows = []
            base = show.copy()
            for strat, g in base.groupby("strategy"):
                gw = int((g["outcome"] == "WIN").sum())
                gl = int((g["outcome"] == "LOSS").sum())
                gp = float(g["pnl_usd"].sum())
                gden = gw + gl
                gwr = (gw / gden * 100.0) if gden > 0 else 0.0
                strat_rows.append(
                    {
                        "strategy": strat,
                        "trades": len(g),
                        "wins": gw,
                        "losses": gl,
                        "win_rate_pct": round(gwr, 2),
                        "net_pnl_usd": round(gp, 6),
                    }
                )
            if strat_rows:
                st.dataframe(pd.DataFrame(strat_rows), width="stretch", hide_index=True)
            else:
                st.info("No per-strategy rows.")

            st.markdown("##### Settlements")
            keep = [
                c
                for c in [
                    "time_pht",
                    "asset",
                    "strategy",
                    "outcome",
                    "entry_side",
                    "winning_side",
                    "entry_price",
                    "shares",
                    "cost_usd",
                    "payout_usd",
                    "pnl_usd",
                    "redeem_status",
                    "window_id",
                ]
                if c in view.columns
            ]
            st.dataframe(view[keep], width="stretch", hide_index=True)
            st.download_button(
                "Export Trade History CSV",
                data=view[keep].to_csv(index=False),
                file_name="turbo_edge_trade_history.csv",
                mime="text/csv",
                key="trade_history_csv",
            )

    # TAB 5: Risk, Heartbeat & Audit Stream
    with tabs[4]:
        rc1, rc2 = st.columns(2)
        with rc1:
            st.markdown("#### Risk State & Kill Floor")
            risk = snap.get("risk")
            if risk:
                st.write(
                    {
                        "high_water_mark": _fmt_micro(risk.get("high_water_mark_micro")),
                        "kill_floor": _fmt_micro(risk.get("kill_floor_micro")),
                        "killswitch_latched": risk.get("killswitch_latched"),
                        "killswitch_reason": risk.get("killswitch_reason"),
                        "updated_pht": _fmt_pht(risk.get("updated_ts")),
                    }
                )
            else:
                st.info("No risk_state row yet.")
        with rc2:
            st.markdown("#### POST /v1/heartbeats Telemetry")
            hb = snap.get("heartbeat", {})
            st.write(
                {
                    "status": hb.get("status"),
                    "last_heartbeat_pht": _fmt_pht(hb.get("last_heartbeat_ts_ms")),
                    "age": _age_text(hb.get("age_ms")),
                    "dead_man_threshold": "10.0s (3.0s cadence)",
                }
            )

        st.markdown("#### System Events / Live Audit Stream")
        events = _df(snap.get("events", []))
        if events.empty:
            st.info("No events yet.")
        else:
            kind_opts = sorted({str(x) for x in events["kind"].dropna().unique()})
            selected_kinds = st.multiselect("Filter event kinds", options=kind_opts, default=[])
            show = events.copy()
            if isinstance(selected_kinds, list) and selected_kinds:
                show = show[show["kind"].astype(str).isin(selected_kinds)]
            show["time_pht"] = show["ts_ms"].map(_fmt_pht)
            if "payload" in show.columns:
                show["payload"] = show["payload"].map(json_dumps_safe)
            keep = [c for c in ["time_pht", "kind", "payload", "id"] if c in show.columns]
            st.dataframe(show[keep], width="stretch", hide_index=True)


def _refresh_now() -> None:
    with contextlib.suppress(Exception):
        st.cache_data.clear()
    st.rerun()


@_fragment(run_every=1)
def render_live(db_path: Path) -> None:
    top_l, top_r = st.columns([6, 1])
    with top_r:
        if st.button("Refresh Now", key="refresh_now_top", use_container_width=True):
            _refresh_now()
    snap = load_snapshot(db_path)
    with top_l:
        st.caption("Auto-refresh: 1s · Read-only DB (WAL-safe) · No bot control")
    render_command_bar(snap)
    render_kpis(snap)
    st.divider()
    render_equity_and_collateral(snap)
    st.divider()
    render_radar(snap)
    st.divider()
    render_tabs(snap)
    st.caption(
        f"Read-only source: {snap.get('db_path')} | live telemetry sidecar | auto-refresh 1s | zero secrets loaded"
    )


def main() -> None:
    st.set_page_config(
        page_title="turbo-edge-live | Quant Command Center",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_css()
    db_path = _db_path()
    with st.sidebar:
        st.markdown("### Desk Controls")
        st.caption("Strict read-only mode (SQLite `mode=ro` + telemetry sidecar).")
        st.code(str(db_path), language="text")
        st.markdown(
            """
            **Active Strategy Guardrails**
            - Assets: `BTC`, `DOGE`, `XRP`, `SOL`
            - Size: `5 shares` · `post_only=True`
            - Stage Early: `15s – 450s`
            - Strike Filter: `≥ 8 bps`
            - Vol Floor: `≥ 4 bps/min × 1.05`
            - Min Net Edge: `≥ 4.5¢`
            - Direction: `z > 0` (Spot = Book)
            - Adverse Cancel: `≥ 5.0 bps`
            - Live Edge Decay Cancel: `< 2.5¢`
            - Max Quote TTL: `12s`
            """
        )
    render_live(db_path)


if __name__ == "__main__":
    main()
