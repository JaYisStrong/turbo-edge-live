# turbo-edge-live

Standalone production-grade Polymarket CLOB V2 maker bot for 15-minute Up/Down
markets (`DOGE`, `XRP`, `SOL` only). Fully isolated from the legacy
`turbo-edge` project: own `.venv`, own `.env`, and its own SQLite WAL database
at `data/live_edge.db`.

## Strategy and trade policy

- Only `fair_value_maker` (`stage_early`, `30s–390s` elapsed) is traded.
- Exactly `5` shares per order; at most `1` concurrent position per coin and
  `3` globally; `$35.00+` must remain liquid at all times.
- `p_model - bid >= 0.045` (4.5c minimum maker edge).
- Flat-strike filter: skip when `|spot - S_0| / S_0 < 0.0003` (3 bps).
- Adverse-selection guard: cancel the resting bid when Binance spot moves
  against the bid side by `>= 0.0008` (8 bps), with a strict `25s` quote TTL.
- PHT (`Asia/Manila`) session guard: entries blocked `00:00–05:30`; all resting
  orders are canceled at `23:59`.
- Trailing `-$10.00` high-water-mark kill floor is stored in SQLite
  `risk_state`; on breach or on any reconciliation mismatch the bot cancels all
  resting orders, latches `KILL_SWITCH`, and waits for `reset-killswitch`.

## Exchange safety pipeline

1. Preflight `GET /tick-size`, `GET /fee-rate`, and `GET /neg-risk` before signing.
2. Decimal-exact tick flooring; never cross the spread.
3. `post_only=True` (GTC) maker orders; `$0` maker fees preserved.
4. `POST /v1/heartbeats` every `5s` (exchange auto-cancels after `10s` silence).
5. Request timeouts are reconciled by order ID before any retry.

## Setup

```bash
cp .env.example .env      # then fill in PRIVATE_KEY, CLOB creds, and RPC URL
.venv/bin/python -m turbo_edge_live derive-keys
.venv/bin/python -m turbo_edge_live approve
```

## Commands

- `derive-keys` — derive and print CLOB L2 API credentials (never logs `PRIVATE_KEY`).
- `approve` — verify/set pUSD allowance for the CTF Exchange and `setApprovalForAll`
  for Conditional Tokens.
- `smoke-test --asset DOGE --shares 5` — one real-money `post_only` 5-share bid
  in `$0.40–$0.50` (`~$2.00–$2.50`), monitored to fill/cancel and settlement,
  with `+10s`/`+30s` markouts recorded. Does not start the automated loop.
- `run` — production loop (discovery, feeds, entries, risk, settlement, redemption).
- `report` — text/JSON summary from SQLite (`--json`, `--limit N`).
- `reset-killswitch` — clear the latched kill switch after a deliberate operator
  review (high water mark and kill floor are preserved).

## Observability

SQLite records windows, orders, fills (`+10s`/`+30s` markouts), positions,
settlements, redemption state, risk state, and structured events. The `report`
command summarizes all of it.

## Tests

```bash
.venv/bin/ruff check src/turbo_edge_live tests
.venv/bin/pytest --cov=turbo_edge_live --cov-fail-under=85 -q
```

All exchange/CLOB/chain interactions are mocked in the unit suite; no test
touches Polymarket, Binance, or Polygon.
