# Week 7 report: styles and markets, days 31-35 (spec v2.2, section 12 "Weeks 6-7")

Status: **every day 31-35 deliverable is built and tested on synthetic data and fixtures; the shared
Weeks 6-7 exit criterion still passes.** Nothing was fetched from a live provider. The market-pack
data parsers (EDGAR, FINRA, CFTC, EIA, ccxt funding and open interest, FRED short rates) read files
in their documented formats and are **not verified live**. The eval matrix, specialist evals and the
ablation ran on scripted fake model servers, so they test the pipeline and the grounding guard, not
model quality. Plan: `docs/BUILD_PLAN_W7.md`. Deviations 111-128. Local git `main`, commits
`656b848` to the report commit, nothing pushed (no remote).

One target missed: the rebuilt desktop sidecar starts in **8.6-11.0 s**, over the spec's 8 s
(details under "Hand-off item (a)").

## Checks at the end

| Check | Result |
|---|---|
| `pytest tests` (full suite, `-o addopts=""`) | **1111 passed**, 0 failed, 1282 s (918 at the end of Week 6). Run started after the last behaviour change; the type-only edits that followed were re-checked with the affected files: 157 + 115 passed |
| `ruff check .`, `ruff format --check .` | clean (273 files) |
| `mypy src` | no issues in 172 files |
| `tsc --noEmit`, `eslint .` | clean |
| `vitest run` | 29 passed (26 before; new `tests/unit/live.test.ts`) |
| `playwright test` (Edge channel) | **10 passed**, 2 skipped (the screenshot tests, as in Weeks 4-6); new test for the profile selector |
| `deploy/smoke_frozen.py` on the rebuilt sidecar | PASS on 5 of 5 runs over the two builds (handshake, `/health`, 401 without or with a bad token, Tauri origin, clean exit); `/health` after 8.6-13.0 s |
| C: free | 9.76 GB at the end (9.26 GB at the start; no installs; `dist/tradeos-engine` rebuilt in place, 205.5 MB) |

Process: unlike Week 6, I ran the full suite and the linters in the middle of the week. That run
found 10 failures in older tests whose expectations the new work changed on purpose (strategy and
vote counts, the specialists now built, the demo brief now having 9 agents, the API's SPY benchmark,
VIX9D/VIX6M breaking two fixture tests); each was fixed in code or in the test with a comment. The
day-by-day split of "full suite before the last commit of each day" was not kept strictly: the full
suite takes 20 minutes, so I ran it twice (middle and end) and the affected test files after each
change.

## Exit criterion (Weeks 6-7, unchanged from Week 6)

| Criterion | Result | Evidence |
|---|---|---|
| `tradeos backtest EURUSD --profile swing_fx` runs with the right costs and sessions | **PASS** | `tests/integration/test_cli_w6.py` passes on the Week 7 tree (FX cost model with `swap_long`, `session=fx_24x5 bars=4h`) |
| `tradeos backtest SPY --profile day_equity` runs with the right costs and sessions | **PASS** | same file: `equity_intraday` costs, `session=XNYS bars=5m eod_flat`, every trade enters and exits on the same New York date |
| All higher-timeframe, session and cost tests pass | **PASS** | `test_resample_htf.py`, `test_clock.py`, `test_pack_g.py`, `test_costs_intraday.py`, `test_strategies_day.py` in the 1111 |

## Day 31-35 deliverables

| Day | Deliverable (spec) | Result | Evidence |
|---|---|---|---|
| 31 | Pack J (stocks): EDGAR earnings dates and Form 4, FINRA short interest | **PASS (fixtures)** | `features/equity.py`: `rs_sector` (incl. Mansfield RS), `earnings_effect` (gap in ATR, RVOL, days since, days to next announced), `short_interest`, `insider_buying`, `float_turnover`. Parsers in `data/market_context.py`, `tradeos import-context`. Tests: `tests/unit/test_pack_jn.py` (prefix and shuffle-future for every indicator, with the future of the benchmark and universe also shuffled; visibility of each publication lag), `tests/unit/test_market_context.py` |
| 31 | Pack N (breadth) from the universe | **PASS** | `features/breadth.py`: McClellan oscillator and summation, TRIN, new highs minus lows, % above 20/50/200 SMA, sector rotation, VIX term structure, optional put/call. Thin universes give NaN (`min_symbols`) |
| 31 | Stocks & ETFs specialist | **PASS (offline)** | `agents/market.py`, `stocks.v1.md`, template and grounding; `tests/unit/test_specialists.py` |
| 32 | Pack K: currency strength, carry, ADR, CFTC COT | **PASS (fixtures)** | `features/fx.py`: `currency_strength`, `carry` (from `RATE:<CCY>`), `dollar_index`, `cot`, `round_levels`; ADR and the Asian range are pack G's (Week 6). `tests/unit/test_pack_klm.py` |
| 32 | Pack L: funding and open interest | **PASS (fixtures)** | `features/crypto.py`: `funding` (90-day percentile), `open_interest`, `basis`, `long_short_ratio`, `weekend_vol` |
| 32 | FX and Crypto specialists | **PASS (offline)** | `fx.v1.md`, `crypto.v1.md`; routing and template tests |
| 33 | Pack M (commodities) | **PASS (fixtures)** | `features/commodity.py`: `term_structure`, `eia_inventory`, `metal_ratios`; COT and month seasonality reused |
| 33 | Strategies 25-33 | **PASS** | `strategies/markets/styles.py` (25, 29, 30, 31, 33), `strategies/position/rotation.py` (26, 27, 28, 32), new indicators `vcp`, `dual_momentum`, `weinstein_entry`. 26, 29, 32 pass the generic look-ahead harness; 25, 27, 28, 30, 31, 33 read context and pass their own prefix, shuffle-future (bars, universe, benchmark) and reason-number tests in `tests/unit/test_strategies_w7.py` |
| 33 | Strategies in the profiles (Week 6 hand-off) | **PASS** | `config/profiles.yaml`: `swing_fx` 25, 33; `swing_crypto` 31; `swing_commodity` 33; `position_etf` 14, 26, 27, 32; `position_equity` 27, 28; `swing_equity` 29, 30 |
| 33 | Commodities specialist | **PASS (offline)** | `commodities.v1.md` |
| 34 | Profile selector, timeframe switcher | **PASS** | the header selector now sets the Ticker view's bar size (`profile-tf`); Playwright test "profile selector brings its bar size..." |
| 34 | Session shading, intraday levels | **PASS (no intraday bars in the e2e data)** | `GET /sessions/{symbol}` (`test_sessions_for_shading_and_profile_aware_indicators`), `sessionBands` (Vitest), bands drawn on the chart; "Intraday levels" adds `prev_levels`, `opening_range`, `session_vwap`. The e2e sandbox holds daily bars only, so the shading was not seen on a real chart |
| 34 | `bar.new` live candles | **PASS** | `pipeline.new_bar_events`, emitted after each scan (`test_api.py` checks the bus), merged by `mergeLiveBar` (Vitest). "Live" = each completed final bar, there is no streaming adapter |
| 34 | Scorecard and leaderboard per profile | **Leaderboard PASS, scorecard deferred** | the leaderboard filters by profile and says so (`lb-profile`); the scorecard needs the Week 8 statistics |
| 34 | Scan and scheduler on 4h and intraday profiles (hand-off 2) | **PASS** | `scan.scan_instants_between`, `scheduler.due`; `tests/unit/test_scan_intraday.py` (FX 4h grid across the clock change, 78 five-minute scans a day, half day to 13:00, catch-up once, scans on `swing_fx`, `swing_crypto`, `day_equity`) |
| 35 | Default profiles backtested | **PASS (synthetic)** | `scripts/backtest_profiles.py` → `docs/week7_profiles_output.md`: 9 profiles, 54 strategy runs, all ran. `pead@20` and `weinstein_stage2` made no trade on random walks |
| 35 | Model eval matrix across the routing presets, model leaderboard | **PASS (fake servers)** | `tradeos llm eval --models presets,fake` → `docs/week7_eval_output.txt`: Free cloud, One key, Local only, EU only and the four Week 3 scenarios meet every target; rows are stored in `llm_eval_runs` (the leaderboard's source) |
| 35 | Specialist evals | **PASS (fake servers)** | 15 cases per market, key factor mentioned in 100% (target 90%), grounding 1.00; `test_evals.py` |
| 35 | 4-vs-12-agent ablation | **PASS (fake servers)** | 4 agents: 6,206 tokens per brief; 12 (Orchestrator's choice, at most 9 per brief): 10,875; grounding, judge and event recall equal at 1.00/5.00/1.00, so fake models cannot show value |
| 35 | README "results by style and market" and "agent ablation" | **PASS** | `README.md` |

## Hand-off items from Week 6

| Item | Result |
|---|---|
| (a) Rebuild the PyInstaller sidecar with the Windows start-up fix, rerun `deploy/smoke_frozen.py` | **Done; start-up target FAIL.** Rebuilt twice (the second from the final tree), 205.5 MB. The smoke contract passes every run, but `/health` comes after 8.6, 11.0, 8.7 and 9.4 s on an idle machine (13.0 s with the test suite running), against 4.4 s in Week 5 and the spec's "usable in under 8 s from a cold start". Likely cause, not measured: since the Week 6 fix the engine imports every strategy (and with them scipy, LightGBM and pandas extensions) before it serves `/health`. No shell was compiled |
| (b) Scan and scheduler on intraday and 4h profiles | **Done** (day 34 row above). The active profiles are unchanged (`swing_equity`, `position_etf`) |
| Strategies 27 and dual momentum need the universe; 19, 20 need the benchmark (entry 85) | The shared context (entry 112) gives every run the universe and the benchmark; 27 and 28 use them. **19 `high52` and 20 `trend_template` still use their Week 5 proxies**: switching them to `rs_sector` changes their signals and was not in this week's list |
| Walk-forward blocks in days for intraday profiles | **Not done.** Not a day 31-35 deliverable; intraday profiles still get one full run |
| FX P&L currency conversion, short-side ordering | **Not done** (decisions for Week 8, see below) |

## Deferred to Week 8 (spec places them there)

HMM regimes, Deflated Sharpe, PBO, bootstrap intervals, the trust badge and the indicator scorecard,
the portfolio layer, pairs trading (34) and the short side with borrow. No Week 7 deliverable needed a
minimum version of them: the strategies are long/flat and the leaderboard shows the existing
multiple-testing line.

## Deviations

111-128 in `docs/DEVIATIONS.md`. The main ones: one shared indicator context for every run (112);
market data only from downloaded files (113); optional fundamentals, MVRV/NVT and a put/call source
not built (114); breadth needs 5 symbols (116); FRED short-rate ids and COT timing (117); strategies
long/flat and flat without their context (120); one output model for the four specialists, and only
earnings feed the hard event rule (122); `bar.new` means each completed bar (124); routing presets
exist for the eval matrix only, not as one-click Settings (126). The spec was not edited.

## Spec review of the diff

- 6.2.7 J-N: each listed indicator is built or named as deferred (114, 119); every built one is
  causal and tested with its publication lag.
- 6.3 strategies 25-33: rules as written, long/flat until day 36 (120); 29's stop is the spec's
  "below the last contraction low"; 30 holds 20 bars; 33 uses COT from the trading day after release.
- 6.8.3-6.8.5: exactly one specialist per brief by asset class; outputs carry the spec's five
  fields; event ids are checked by the guard; prompts carry "must not" lists.
- 6.9: profile strategy lists now match the spec's table except 34 (Week 8) and `sma_cross` kept in
  `position_etf` from Week 1.
- 3.1 and 8.2: scan instants stay UTC; intraday bars use the intraday finality delay.

## Not verified

- Every live source behind packs J-N: EDGAR submissions and Form 4 layout, FINRA file columns and the
  8-day publication lag, CFTC column names and market names, the FRED `IR3TIB01..M156N` ids, EIA API
  v2 shape, ccxt funding and open-interest fields, Yahoo `^VIX9D` and `^VIX6M`.
- Breadth on a broad universe: the tests use 8-9 synthetic symbols; nothing ran on the S&P 100.
- Any real model: presets, specialist evals and the ablation ran on fake servers that answer with
  the templates, which is why every quality score is perfect.
- Strategy quality: all backtests are on random walks with synthetic context.
- Session shading and intraday levels on a real intraday chart (the e2e data is daily); the scheduler
  firing intraday scans in a running engine (only `tick` and `due` were tested).
- The desktop shell with the new sidecar (not compiled, as instructed); the start-up time above.

## What Week 8 needs first

1. Sidecar start-up: measure the frozen engine's import time and move the strategy preload (the
   Week 6 deadlock fix) off the path to `/health`, or load only the active profiles' strategies,
   to get back under 8 s.
2. The short side (day 36) for FX, crypto and commodities: 25, 31 and 33 have their SELL legs
   written as "flat" and will need them, and a decision on FX P&L in non-USD quote currencies.
3. Walk-forward blocks counted in days for intraday profiles, so day profiles get out-of-sample slices.
4. The statistics module (Deflated Sharpe, PBO, bootstrap) to finish the per-profile scorecard and
   the trust badge on the leaderboard.
5. Switch 19 and 20 to the real benchmark (`rs_sector`) and re-baseline their tests.
6. Live checks of each market-data format with one real downloaded file each, before trusting any
   pack J-N number.

Skipped or not checked: everything under "Not verified"; no live provider and no real model was
called. Main risk: the start-up time regression and unverified provider formats.
