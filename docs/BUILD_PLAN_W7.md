# TradeOS Week 7 build plan: styles and markets, second half (spec v2.2, section 12 "Weeks 6-7", days 31-35)

Same rules as earlier weeks: paper-only, no real keys or paid services, no network except localhost and the pip/npm registries, D1-D13 accepted, spec not edited. Deviations continue at entry 111. Desktop shell not compiled, no system toolchain. Before the last commit of each day: full Python suite, ruff, mypy, tsc, ESLint, Vitest, Playwright (Edge).

## Days and deliverables (spec table, days 31-35)

| Day | Spec deliverable | Plan |
|---|---|---|
| 31 | Packs J (stocks) and N (breadth): EDGAR earnings dates and Form 4, FINRA short interest, breadth from the universe; **Stocks & ETFs specialist** | Shared plumbing first: one `build_context` that gives every run (backtest, walk-forward, scan) the benchmark, the stored context series visible at each bar and the watchlist universe. Parsers for EDGAR (earnings 8-K item 2.02, Form 4 purchases), FINRA short interest, VIX9D/VIX6M. Pack J indicators, pack N indicators. Specialist agent infrastructure (output model, slice, grounding ids, prompts, templates, router) with Stocks first |
| 32 | Packs K (forex) and L (crypto): currency strength, carry, ADR, CFTC COT, funding and open interest; **FX and Crypto specialists** | Pack K (currency strength, carry, dollar proxy, COT, round numbers; ADR and Asian range already exist in pack G), CFTC COT and FRED rate parsers, pack L (funding, open interest, basis, long/short ratio, weekend volatility), ccxt-format parsers, FX and Crypto specialists |
| 33 | Pack M (commodities); strategies 25-33; **Commodities specialist** | Pack M (term structure, EIA inventories, ratios; COT and seasonality reuse), strategies 25-33, added to the profiles per the Week 6 hand-off, Commodities specialist |
| 34 | App: profile selector, timeframe switcher, session shading, intraday levels and `bar.new` live candles; scorecard and leaderboard per profile | Scan and scheduler on 4h and intraday profiles (hand-off item 2), `bar.new` events, API for profiles, specialist tabs. Profile selector, timeframe switcher, session shading and intraday-levels overlay in the Ticker view. Leaderboard per profile from stored runs. **Scorecard is Week 8 (day 36-40): the leaderboard ships without it** |
| 35 | Default profiles backtested; model eval matrix across routing presets and model leaderboard; specialist evals; 4-vs-12-agent ablation; README sections | Backtest every default profile on synthetic data; specialist eval cases (15 per market) on the template/fake providers; eval matrix, leaderboard and ablation harness run offline (no real model); README sections that say plainly the numbers are synthetic and offline |

Hand-off items from the Week 6 report: (a) rebuild the PyInstaller sidecar and rerun `deploy/smoke_frozen.py` (day 34, packaged-engine task only); (b) scan and scheduler on 4h and intraday profiles (day 34 depends on them, built first); strategies 27 and dual momentum need the universe, 19, 20 and 28 need the benchmark: solved by the shared context.

## Exit criteria

The spec gives one exit criterion for Weeks 6-7 (already met by Week 6, must still hold): `tradeos backtest EURUSD --profile swing_fx` and `tradeos backtest SPY --profile day_equity` run with the right costs and sessions, and all higher-timeframe, session and cost tests pass. Week 7 adds, from the day table: every day's deliverable present and tested, every new indicator causal (prefix invariance and shuffle-future), every new strategy passing the look-ahead harness, the four specialists grounded, the default profiles backtested, the app changes working in Playwright.

## What I defer and why

| Item | Why |
|---|---|
| HMM, Deflated Sharpe, PBO, bootstrap, trust badge, scorecard, robustness grids, portfolio layer, pairs (34), shorts and borrow | Spec places them in Week 8. The day 34 "scorecard" is the scorecard of 6.2 and needs the statistics: leaderboard only |
| Short legs of 25 and 33 | Short side is engine work, day 36. Both strategies emit SELL as "flat" in long/flat runs, and the profiles keep `allow_short` |
| Optional fundamentals (Piotroski, Altman, accruals), MVRV and NVT, put/call | Marked optional in 6.2.7, no free source verified offline |
| Continuous futures and roll dates | The spec itself says the futures adapter is not in v2.1 (decided) |
| Real providers (EDGAR, FINRA, CFTC, FRED rates, ccxt funding and open interest, EIA) | Parsers written against documented formats and tested on fixtures; **not verified live** |
| Real-model evals, ablation and model leaderboard numbers | No keys. Harnesses run on the offline providers and say so |
