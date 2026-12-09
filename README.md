# TradeOS

A plugin-based signal operating system: every strategy speaks one contract, every signal carries
evidence, every claim is backtested with costs against buy-and-hold.

> **Disclaimer.** TradeOS is an educational research tool. It produces signals. The optional paper-trading
> module places **simulated** orders only, and TradeOS never trades real money. Nothing it outputs is
> financial advice. The code has no live-trading path and refuses live broker endpoints.

**Status: the Week 9 build (spec v2.2) is complete on synthetic data; it has never run on real market data
and no installer exists.** Read `docs/WEEK9_REPORT.md` (exit criteria, what was never run against real data or
services, what must happen before anyone puts real money near it). Plans and reports: `docs/BUILD_PLAN_W*.md`,
`docs/WEEK*_REPORT.md`. Departures from the spec: `docs/DEVIATIONS.md`. Release steps: `docs/RELEASE_CHECKLIST.md`.

## Architecture

```mermaid
flowchart LR
  subgraph Data
    A[Adapters: Yahoo, Stooq, ccxt, Dukascopy, Alpaca data, synthetic] --> S[(DuckDB store<br/>bars, signals, runs)]
  end
  S --> F[Indicators ~150<br/>causal, prefix-invariant]
  F --> ST[35 strategies<br/>one Signal contract]
  ST --> E[Ensemble + regime<br/>rules or HMM]
  E --> R[Risk sizing L6]
  R --> PL[Portfolio plan<br/>caps, vol target, turnover]
  PL --> PT[Paper module<br/>guard, limits, kill switch]
  PT --> B1[Local broker<br/>backtest cost model]
  PT --> B2[Alpaca PAPER adapter<br/>paper URL only]
  E --> AG[12 agents + grounding guard<br/>briefs, alerts]
  S --> BT[Backtest, walk-forward,<br/>bootstrap, DSR, PBO, robustness]
  API[FastAPI: REST + WebSocket] --- S
  API --- UI[React app: browser or Tauri desktop]
```

One engine process owns the database (`engine.lock`); the CLI, the browser app and the desktop shell are clients of it.

## The 7 apps

Screenshots are of the synthetic demo (`docs/screens/`, dark and light). They show the layout, not real results.

| App | What it does | Screenshot |
|---|---|---|
| Signal board | Watchlist grid, action, confidence, regime, agreement; **Portfolio plan** panel (weights, clusters, volatility against target, exposure) | ![](docs/screens/1-signal-board-dark.png) |
| Ticker view | Candles, sessions, indicator panes, vote table, your XTB trades, **pairs view** (spread, z, legs) | ![](docs/screens/2-ticker-dark.png) |
| Backtest lab | Equity against buy-and-hold, metrics, trades, compare; **Robustness**, **Portfolio** and **Regime** tabs | ![](docs/screens/3-backtest-dark.png) |
| Leaderboard | Out-of-sample Sharpe with interval, Deflated Sharpe, PBO, trust badge; pairs; indicator scorecard | ![](docs/screens/4-leaderboard-dark.png) |
| Agents | Briefs, live agent trace, budget meters | ![](docs/screens/5-agents-dark.png) |
| Paper trading | Equity against backtest equity, positions, orders, limits left, kill switch (always visible) | ![](docs/screens/7-paper-trading-dark.png) |
| Settings | Providers, routing, portfolio and risk, paper trading, keys | ![](docs/screens/6-settings-dark.png) |

## Install and run

Three run modes, three operating systems. **Only "local mode on Windows" has been run.**

| Mode | Windows | macOS | Linux |
|---|---|---|---|
| **Local** (a Python engine and the web app in your browser) | `scripts\setup.ps1`, then `.\.venv\Scripts\tradeos ui` | `./scripts/setup.sh`, then `.venv/bin/tradeos ui` (written, not run) | same as macOS (written, not run) |
| **Desktop** (Tauri shell around the packaged engine) | installer: **not built** (needs MSVC build tools, Rust, PyInstaller; `docs/DESKTOP_BUILD_REPORT.md`) | **not built** | **not built** |
| **Hosted** (Docker and Caddy on a server you own) | `docker compose -f deploy/docker-compose.yml up -d` after `tradeos set-password`; needs a domain: **never run** | same | same |

`tradeos ui` opens http://127.0.0.1:8000. `tradeos demo` is offline: synthetic data, a scan, template briefs, a backtest. No key is needed for it.

### Quick start (source install)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\tradeos init
.\.venv\Scripts\tradeos fetch --symbols SPY --source synthetic
.\.venv\Scripts\tradeos backtest SPY --strategies sma_cross@20_50
.\.venv\Scripts\tradeos demo
```

`--source synthetic` is offline. `yahoo` needs `pip install -e ".[yahoo]"`. Web app (only to rebuild it): `cd web; npm ci; npm run build`.

## Keys guide

Nothing needs a key to run the demo. Put optional keys in `.env` (copy `.env.example`), in Settings, Keys (desktop mode stores them in the OS keychain),
or in the server environment (hosted mode). Keys are never written to the YAML config; the loader refuses a literal secret.

| Key | Used for | Without it |
|---|---|---|
| `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `MISTRAL_API_KEY`, `HF_TOKEN` | LLM briefs (any one is enough; a local Ollama needs none) | template briefs |
| `FRED_API_KEY`, `FINNHUB_API_KEY`, `EIA_API_KEY`, `SEC_USER_AGENT` | macro, news, commodities, EDGAR | those context series are missing and named as missing |
| `ALPACA_KEY_ID`, `ALPACA_SECRET` | Alpaca data (intraday US stocks) and the Alpaca **paper** broker. **Paper keys only** (key id starts with `PK`); a live key is refused | Yahoo daily bars; the local paper broker |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `SLACK_WEBHOOK_URL`, `SMTP_*`, `ALERT_EMAIL_TO` | alerts, including paper fills and kill-switch trips | alerts stay in the app |

## Paper trading (simulated orders only)

Off by default. To turn it on, set `paper.enabled: true`, list the profile under `paper.profiles` and set `paper_enabled: true` on that profile
(all three are needed; Settings, Paper trading edits the first two). Then `tradeos paper start` (or the Start button).

- `local` broker: fills at the next bar's open with the profile's backtest cost model; offline.
- `alpaca_paper` broker: only `https://paper-api.alpaca.markets`; the URL is parsed and compared exactly, base-URL environment overrides are ignored.
- Safety: deterministic `client_order_id`, write-ahead `pending` rows, reconcile before sending, limits (orders per day, daily loss, open positions, broker errors),
  stale-data trip, per-account kill switch (`kill.flag` plus `paper_state`), reset only when reconciled and flat.
- `tradeos paper kill` works with the engine running, hung or absent. `tradeos portfolio plan` shows what the next orders come from.

`python scripts/week9_paper_week.py` runs a simulated week: `docs/week9_paper_session_output.txt`.

## Results (all on synthetic random-walk data: they say nothing about real markets)

| What | Where | Reading |
|---|---|---|
| Every default profile, every strategy | `docs/week7_profiles_output.md` | each profile runs end to end with its own bar size, session and cost model |
| Portfolio backtest, regime compare, statistics | `docs/week8_exit_output.txt` | every cap respected in 2,007 plans; the "hmm" winner is noise; 0 of 12 strategies get the robust badge on random walks |
| Agent ablation (fake models) | `docs/week7_eval_output.txt` | 4 and 12 agents tie on quality; 12 cost about 75% more tokens |
| Paper week (local broker) | `docs/week9_paper_session_output.txt` | zero reconciliation mismatches over 5 sessions |
| Final evaluation re-run | `docs/WEEK9_REPORT.md` | synthetic only |

Most strategies do not beat buy-and-hold after costs; the leaderboard says so and the trust badge exists to keep that visible.

## Rules the code enforces

- Instants are UTC-aware datetimes. A bar is visible only when `close_ts <= decision_time - latency_s`.
- A decision on bar *t* fills at the open of bar *t+1*.
- `scan_id`, run ids and `client_order_id` are deterministic hashes.
- DuckDB admits one writer: the store holds an OS lock on `engine.lock`.
- Nothing places an order unless paper trading is explicitly enabled, the session is started and no kill is set.

## Checks

```powershell
.\.venv\Scripts\python -m pytest
.\.venv\Scripts\ruff check . ; .\.venv\Scripts\ruff format --check .
.\.venv\Scripts\mypy src
cd web; npx tsc --noEmit; npx eslint .; npx vitest run; npx playwright test   # Playwright drives the installed Edge
```
