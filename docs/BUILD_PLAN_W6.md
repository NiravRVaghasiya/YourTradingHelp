# TradeOS Week 6 build plan: styles and markets, first half (spec v2.2, section 12 "Weeks 6-7", days 26-30)

Same rules as earlier weeks: paper-only, no real keys or paid services, no network except localhost and the pip/npm registries, D1-D13 accepted, spec not edited. Deviations continue at entry 99. Desktop shell not compiled, no toolchain installed. C: 8.6 GB free at the start (stop under 4 GB, clean under 6 GB).

The spec has one table for Weeks 6-7 (days 26-35) and one exit criterion. I split it at day 30: **Week 6 = days 26-30**, Week 7 = days 31-35 (packs J, K, L, M, N, the market specialists, strategies 25-33, the app changes, default-profile backtests and the evals). The Week 6 exit criterion is the spec's own sentence: `tradeos backtest EURUSD --profile swing_fx` and `tradeos backtest SPY --profile day_equity` run with the right costs and sessions, and all higher-timeframe, session and cost tests pass. Both commands need day 30's strategies 21-23 and day 28's pack G, so those are in.

## Days and deliverables

| Day | Spec deliverable | Plan |
|---|---|---|
| 26 | Profile model and loader, `instruments.yaml`, session-aware resampling, higher-timeframe alignment and its tests | `Profile` validation (strategy keys exist, 4h on XNYS refused, HTF not finer than the primary), all 9 default profiles in `config/profiles.yaml` (strategies that exist; the rest named in DEVIATIONS), instruments with swaps, financing, funding and spread, `data/resample.py` (anchored intraday buckets, 1w, 1M, completed bars only, calendar-aware `close_ts` for 1w and 1M), `features/htf.py` (`htf_align`, `htf_feature`, `partial=True`), property and fixture tests |
| 27 | Cost models per market and intraday backtest rules | `CostModel` family: equity, equity_intraday, fx, fx_intraday (swap each 17:00 NY rollover, triple on Wednesday), cfd (spread + daily financing), crypto and crypto_intraday (maker/taker, perpetual funding every 8 h); `futures` stays unsupported (spec). Engine: fills in session only, `eod_flat` at the last bar's close, `skip_open_bars`, missing bars give no fill, intraday returns folded into daily returns for metrics; tests per rule |
| 28 | Intraday adapters (Yahoo intraday, Dukascopy, ccxt intraday, optional Alpaca); pack G | Yahoo 4h from 1h through the resampler, history limits from config, Dukascopy (bi5 tick parser and bar builder, injected fetcher), ccxt intraday test, Alpaca (injected HTTP); pack G indicators needed by strategies 21-24 plus the cheap ones |
| 29 | Packs H and I; Shiller and FRED T-bills | Subset of H and I (listed in the report), Shiller CAPE parser and `risk_free: fred_dtb3` from stored DTB3 |
| 30 | Strategies 21-24 with intraday tests | `orb@15`, `vwap_revert@2sd`, `intraday_momentum`, `session_breakout`; prefix, shuffle-future, session and `eod_flat` tests on intraday bars; `swing_fx` and `day_equity` run end to end on synthetic data |

Before the last commit of each day: full Python suite, ruff, mypy, tsc, ESLint, Vitest, Playwright (Edge).

## Exit criteria (copied from section 12, Weeks 6-7, the part this week can show)

`tradeos backtest EURUSD --profile swing_fx` and `tradeos backtest SPY --profile day_equity` run with the right costs and sessions, and all higher-timeframe, session and cost tests pass.

## What I defer and why

| Item | Why |
|---|---|
| HMM, Deflated Sharpe, PBO, bootstrap, trust badge, scorecard, robustness grids, portfolio layer, pairs, shorts and borrow | The spec places them in Week 8 (days 36-40); no Week 6 deliverable reads them. The Auditor still says `not computed` |
| Packs J, K, L, M, N (stocks, forex, crypto, commodities, breadth) and strategies 25-33 | Days 31-33. `swing_fx` therefore lists only strategies 1-4, 14, 15 that exist |
| Short side in the engine | Week 8 (day 36). Profiles keep `allow_short` but FX and crypto profiles run long/flat and the CLI says so |
| Walk-forward blocks counted in days for intraday | Not in the Week 6 list. Intraday profiles run one full-history run and are marked insufficient evidence below 1 year |
| App changes (profile selector, timeframe switcher, session shading, `bar.new`) | Day 34 |
| Items on the Week 5 hand-off that no Week 6 deliverable needs (web first-run wizard, hosted login screen, fragment port, tray actions, TOTP replay) | Not widened |
| Pack G items that need data this build cannot supply or that no listed consumer needs: pre-market high/low (extended hours), market profile / TPO | Logged in the report |
