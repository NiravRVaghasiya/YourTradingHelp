# YourTradingHelp

A research app for trading signals. It downloads market prices, runs 32 strategies over them, combines
their votes into one signal per ticker, and backtests every strategy, after costs, against simply
buying and holding. An AI model can write a short brief explaining each signal.

> **Not financial advice.** YourTradingHelp is an educational research tool. It cannot place real orders:
> its paper-trading module sends **simulated** orders only and refuses live broker accounts.

![Signal board](docs/screens/1-signal-board-dark.png)

## What's inside

| Screen | What it shows |
|---|---|
| Signal board | Your watchlist: each ticker's signal, confidence, market regime, and a portfolio plan |
| Ticker view | Price chart with indicators, how each strategy voted, and pairs trades |
| Backtest lab | A strategy's equity curve against buy-and-hold, its trades, and robustness tests |
| Leaderboard | Strategies ranked on data they were not tuned on, with a trust badge |
| Agents | AI briefs on the signals, and what they cost |
| Paper trading | Simulated positions and orders, daily limits, and a kill switch |
| Settings | AI provider, risk and portfolio settings, keys |

Screenshots of every screen, in dark and light themes, are in [docs/screens](docs/screens).

## Install

### Desktop app (Windows)

A portable app: no installer, nothing to set up. Build it once:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[desktop,dev]"
cd web; npm ci; cd ..
.\.venv\Scripts\python deploy\build_portable.py
```

You need Python 3.11+, Node.js 20+ and Rust (MSVC). The build creates
`dist\YourTradingHelp-<version>-windows-x64.zip`. Unzip it anywhere and run `YourTradingHelp.exe`. The app is
unsigned, so Windows SmartScreen warns on first run: choose **More info**, then **Run anyway**.

Your data and keys are not stored in the app folder. Data goes to `%APPDATA%\dev.yourtradinghelp.desktop` and
keys to Windows Credential Manager, so you can replace or move the app freely.

### From source (Windows, macOS, Linux)

Runs the app in your browser:

```powershell
.\scripts\setup.ps1          # macOS and Linux: ./scripts/setup.sh
.\.venv\Scripts\yth ui       # opens http://127.0.0.1:8000
```

The setup script installs everything, builds the web app, and runs an offline demo to check that it works.
Only Windows has been tested; the macOS and Linux script has not been run.

## First run

1. Open **Settings, Keys** and paste a key from any one AI provider (see below).
2. Type your tickers in **Settings**, Watchlist, then press **Run scan**. Daily prices are downloaded from
   Yahoo, which needs no key.
3. Open the **Leaderboard** and **Backtest lab** to see which strategies, if any, beat buy-and-hold.

To try it without any key or network: `yth demo` runs everything on made-up data.

## Keys

**One AI provider key is the only key you need.** The app asks that provider for its model list and picks a
fast and a strong model; you can change the pick in Settings, Routing. Without any key, briefs fall back to
templates.

| Key | What it adds |
|---|---|
| One of `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `MISTRAL_API_KEY`, `HF_TOKEN` (a local Ollama needs none) | AI-written briefs |
| `FRED_API_KEY`, `FINNHUB_API_KEY`, `EIA_API_KEY`, `SEC_USER_AGENT` | Macro data, news, commodities, SEC filings |
| `ALPACA_KEY_ID`, `ALPACA_SECRET` (paper keys only, starting with `PK`) | Intraday US stock data and the Alpaca paper broker |
| `TELEGRAM_*`, `SLACK_WEBHOOK_URL`, `SMTP_*`, `ALERT_EMAIL_TO` | Alerts outside the app |

Enter keys in **Settings, Keys**. The desktop app keeps them in Windows Credential Manager. From source, you
can instead put them in `.env` (copy `.env.example`).

## Paper trading

Paper trading is off by default and only ever sends simulated orders. To turn it on, set `paper.enabled: true`
in Settings, Paper trading, tick a profile in its list, and set `paper_enabled: true` on that profile in `profiles.yaml`. Then
press **Start** (or run `yth paper start`).

- **Local broker** (default): fills at the next bar's open price, with the same costs the backtest uses. Works offline.
- **Alpaca paper broker**: talks only to Alpaca's paper API; live keys and live URLs are refused.
- **Kill switch**: cancels every order, closes every position and blocks new ones. It is always visible in the
  app, and `yth paper kill` works even if the app is frozen.

## Before real money

This app has no way to send a real order, on purpose. If you trade real money, do it yourself at a broker and
use this app as one input among many.

1. **Test on real prices first.** Expect most strategies to lose to buy-and-hold after costs. A "robust"
   badge means "look closer", not "safe".
2. **Watch for survivorship bias.** The watchlists are today's names, so past results on them look better
   than they really were.
3. **Paper trade for weeks**, and compare fills and slippage with what the backtest assumed.
4. **Practise the kill switch**, from the app and from the command line.
5. **Remember the limits.** Free data has gaps and errors, AI briefs can be wrong, and a signal is a prompt
   to think, not an instruction. Never risk money you can't afford to lose.

## Command line

`yth --help` lists every command. The most used:

| Command | Does |
|---|---|
| `yth ui` | Start the app in your browser |
| `yth demo` | Offline demo on made-up data |
| `yth fetch --symbols SPY` | Download price bars |
| `yth scan` | Compute signals for your watchlists |
| `yth backtest SPY --strategies sma_cross@20_50` | Backtest a strategy against buy-and-hold |
| `yth paper status` / `start` / `stop` / `kill` | Control paper trading |
| `yth backup` / `restore` | Back up or restore the database |

## For developers

Python engine (FastAPI, DuckDB) in `src/yourtradinghelp`, React app in `web`, desktop shell (Rust, Tauri) in
`src-tauri`. Run the checks before committing; CI runs the same ones on Windows and Linux:

```powershell
.\.venv\Scripts\python -m pytest
.\.venv\Scripts\ruff check . ; .\.venv\Scripts\ruff format --check . ; .\.venv\Scripts\mypy src
cd web; npm run typecheck; npm run lint; npm test
```

Design decisions and departures from the original spec are in [docs/DEVIATIONS.md](docs/DEVIATIONS.md);
release steps are in [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md).

## License

MIT. See [LICENSE](LICENSE).
