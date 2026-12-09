# Week 8 report: advanced strategies, statistics and portfolio, days 36-40 (spec v2.2, section 12)

Status: **Part 1 (sidecar start-up) is fixed and measured. Every Week 8 exit criterion passes on
synthetic data. Days 36, 37, 38 and 40 are built and tested. Day 39 (Chronos band, sentiment voter)
is deferred.** Nothing was fetched from a live provider and no model was called. Plan:
`docs/BUILD_PLAN_W8.md`. Deviations 129-144. Local git `main`, commits `ff1c912` (Part 1) to
the report commit. Nothing was pushed (there is no remote).

## Part 1: packaged sidecar start-up (`docs/STARTUP_FIX.md`, commit `ff1c912`)

| | `/health` after start (frozen exe, `deploy/smoke_frozen.py`) |
|---|---|
| Before (Week 7 build, 5 runs) | 9.9 to 12.4 s, median 11.9 s |
| After (rebuilt, 20 runs) | **median 2.3 s, max 5.0 s**. The 5.0 s run was the first one after the rebuild (cold OS cache); the warm runs took 2.1 to 3.5 s. All 20 PASS with exit code 0 |

Cause, measured with `python -X importtime`: `discover()` imported `scipy.stats` (7.2 s) and
`lightgbm` (2.9 s) through one ML strategy and one indicator. Total imports dropped from 16.8 s to
6.5 s on this machine. The fix makes those imports lazy, and a preload thread imports the native
modules while uvicorn starts. The stdin watcher starts only after that thread finishes, so the
Week 6 deadlock order is kept. The guards are `tests/unit/test_startup_imports.py` (3 tests) and the
unchanged `tests/integration/test_desktop_smoke.py`. I did not change the PyInstaller options: the
build is already onedir, UPX is off, and the heavy unused modules are already excluded.

## Checks at the end

| Check | Result |
|---|---|
| `pytest tests` (full suite, `-o addopts=""`) | **1166 passed, 2 failed**, 1495 s, on the final code. Both failures were generated API files that were out of date (`web/openapi.json`, `web/src/api/types.gen.ts`). I regenerated and committed both, then reran both tests: pass. One change came after that run: the portfolio HIGH_VOL haircut fix (`35558f1`). `test_cli_w8.py` and `test_portfolio.py` passed after it (18 passed) |
| `ruff check .`, `ruff format --check .` | clean (296 files) |
| `mypy src` | no issues in 182 files |
| `tsc --noEmit`, `eslint .` | clean |
| `vitest run` | 29 passed |
| `playwright test` (Edge) | **10 passed**, 2 skipped (the screenshot tests, as in earlier weeks). The first run failed because `web/dist` was stale; it passed after `npm run build`. The keyboard test now also checks the DSR, PBO and Trust columns |
| C: free | 9.85 GB at the end (9.89 GB at the start) |

## Exit criteria (spec section 12, Week 8)

| Criterion | Result | Evidence |
|---|---|---|
| `tradeos portfolio backtest --profile swing_equity` runs walk-forward with every cap respected | **PASS (synthetic)** | `docs/week8_exit_output.txt`: full, validation and OOS slices; 0 of 2007 plans break a cap (gross, net, position, cluster). `tests/integration/test_cli_w8.py`; cap property tests in `tests/unit/test_portfolio.py` (3 allocations x 3 seeds, with shorts and a sector map) |
| `tradeos regime compare` reports a winner | **PASS (synthetic)** | Output: `winner: hmm (HMM mean Sharpe 0.27 > rules 0.26 and worst drawdown -1.4% >= -2.3%)`, validation slice only (D12). The margin is tiny and the data are random walks, so this winner means nothing about real markets |
| The leaderboard shows confidence intervals, Deflated Sharpe, PBO and trust badges | **PASS** | `GET /leaderboard` returns `ci_low/ci_high`, `cagr_ci_*`, `dsr`, `pbo`, `n_trials`, `badge`, `badge_reasons` and badge counts. The Leaderboard screen draws the bootstrap whisker and shows the DSR, PBO and Trust columns (Playwright) |
| The random-walk test gives the robust badge to 5% of strategies or fewer | **PASS** | `test_random_walk_strategies_get_the_robust_badge_at_most_5_percent`: 200 random-walk universes, 12 configurations each, 0% robust. Stored runs: 0 of 12 robust on synthetic SPY (`test_w8_stats.py`, exit output) |

## Day 36-40 deliverables

| Day | Deliverable | Result | Evidence |
|---|---|---|---|
| 36 | Short side: per-profile shorting, borrow costs, eligibility, short sizing | **PASS** | The engine holds signed positions: mirrored stop and target, `max(open, stop)` gap fills, flips, lockout per side. Short costs: equity borrow, FX `swap_short`, CFD financing, crypto funding or margin borrow. `risk/shorts.py` screens on $20M average dollar volume, a $5 price and `hard_to_borrow`. A short's size includes its expected carry. `tests/unit/test_shorts.py` (10) |
| 36 | SELL legs of 25, 31, 33 | **PASS** | Tri-state output (BUY long, SELL short, HOLD flat) through `short_capable`. Every other strategy stays long/flat (deviation 131). `test_strategies_w7.py`, with a mirrored-carry case for 25 |
| 36 | FX P&L in non-USD quote currencies | **Decided** | Safest reading: P&L stays in the quote currency, and a non-USD-quoted FX instrument is refused with a message. Nothing is converted at a guessed rate (deviation 129) |
| 36 | Walk-forward blocks counted in days (intraday) | **PASS** | `make_blocks_by_day`: blocks start at a session start, and the split moves forward to the next session start. `tests/unit/test_walkforward_days.py` (4). The intraday profiles now get walk-forward slices once they have 546 or more sessions |
| 36 | Bootstrap CIs, Deflated Sharpe, PBO, trust badge | **PASS** | `backtest/stats.py`, `backtest/leaderboard.py` (writes `stat_checks`). `tests/unit/test_stats.py` (13), `tests/integration/test_w8_stats.py` (3) |
| 36 | Robustness grids, heatmaps, smoothness | **PASS (CLI)** | `tradeos backtest SYMBOL --strategy KEY --grid a=..,b=..` sweeps the validation slice only, prints the heatmap and smoothness, flags a lucky spike and stores the result in `robustness_runs`. The app's Robustness tab is Week 9 |
| 36 | Wire DSR, PBO and parameter stability into the Auditor | **PASS** | `agents/audit.py`: three new checks, each `not computed` when its input is missing |
| 36 | 19 and 20 on the real benchmark | **PASS** | `high52` and `trend_template` use `rs_sector` and are now `needs_context`. Tests re-baselined, with no-benchmark, lagging-benchmark, prefix and shuffle-future cases (`test_strategies_w5.py`) |
| 37 | Pairs trading (34) | **PASS (module + CLI)** | `strategies/statarb/pairs_coint.py`: Engle-Granger and ADF with MacKinnon critical values, half-life, correlation, OLS and Kalman hedges, z-score rules, a screen on each block's training window, pair breaks, and a two-legged backtest with costs on both legs and borrow on the short leg. `tradeos pairs screen`, `GET /pairs`. `tests/unit/test_pairs.py` (8): causality of hedges, signals and screens |
| 38 | HMM regime detector, `regime compare`, promotion rule | **PASS** | `ensemble/regime_hmm.py`: numpy Gaussian HMM, its own forward filter, the label rule, Hungarian matching, hysteresis. `ensemble/compare.py`, `tradeos regime compare`, `GET /regime/{symbol}?method=hmm`. `tests/unit/test_regime_hmm.py` (6): prefix, shuffle-future, permutation-invariant labels, no TREND_UP in a bear fit, identity match on a refit |
| 39 | Chronos band (13), sentiment voter (35) | **Deferred** | Chronos needs torch and a model download, which the no-network rule forbids; the voter's evidence gate needs sentiment history. Neither is in the exit criteria (deviation 144) |
| 40 | Portfolio layer and portfolio backtest | **PASS** | `portfolio/allocator.py` (equal, inverse-vol, risk parity on Ledoit-Wolf; clusters at rho 0.7; sector caps with a map; vol target with the HIGH_VOL halving applied once; gross and net caps; turnover) and `portfolio/portfolio_bt.py`. Vol targeting is within 10% on a known covariance (`test_portfolio.py`, 15 tests) |

## Deviations

Entries 129-144 in `docs/DEVIATIONS.md`. The main ones:

- FX P&L stays in USD-quoted pairs only (129).
- Shorts come only from the tri-state strategies 25, 31 and 33; trend strategies stay long/flat (131).
- Some short-cost choices are conservative: no funding credit, CFD financing charged on shorts (132).
- Intraday walk-forward counts sessions (134).
- PBO runs over a symbol's strategy keys, so it is undefined below 10 configurations (135).
- statsmodels and hmmlearn are replaced by numpy code. ADF p-values are interpolated from MacKinnon critical values, and HMM refits are warm-started with at most 8 EM steps (138, 140).
- Pairs have their own runner and are not in the leaderboard yet (139).
- `regime compare` leaves the trainable voters out and does not rewrite `regime.method` (141).
- The portfolio has no sector data, so sector caps apply only with a map; `portfolio plan` is not built (142).
- Chronos, the sentiment voter and the indicator scorecard are deferred (144).

The spec was not edited.

## Spec review of the diff

- 6.5: the fill and stop rules are mirrored for shorts. Statistics follow D12: PBO on the validation slice; DSR and the interval on the OOS slice, deflated by the trial count. A grid's cells add to the trial count. `--grid` sweeps the validation slice only.
- 6.6 and 6.6.1: shorting is per profile; FX, crypto and commodity profiles are on by default. Stocks are screened; borrow is charged per day on short notional. The HIGH_VOL haircut is applied once in the portfolio, fixed in `35558f1`.
- 6.6.2: steps 1-6 run in order, and the ceilings hold through every step. The backtest reports gross and net exposure, turnover, effective bets and the largest cluster.
- 6.4: only filtered probabilities are used. Labels come from emission parameters, and hysteresis needs 0.6 for 2 bars. Promotion uses Sharpe and drawdown on the validation slice.
- 6.3.3: the screen thresholds are as written (p < 0.05, half-life 3-60, correlation > 0.5), and the rules use z = 2, 0.5 and 4 and 3x the half-life.
- 11.2.1: borrow accrual, unsized ineligible shorts, every portfolio cap and the vol-target tolerance are tested. The badge test runs 200 random-walk universes. "Deflated Sharpe and PBO match published worked examples" is **not** tested: no worked-example numbers were available offline.

## Not verified

- Any real market data. Every statistic, pair screen, HMM fit and portfolio run was on random walks; the "hmm" winner is noise.
- DSR and PBO against the published worked examples (see above).
- The MacKinnon p-value interpolation against statsmodels (statsmodels is not installed).
- The intraday walk-forward on a real year of 5-minute bars: the tests use synthetic session dates, and the Yahoo limit of 60 days still gives one full run.
- The packaged desktop shell with the new sidecar: no shell was compiled, as instructed. I measured the start-up time with `smoke_frozen.py` only.
- Short costs against any broker's real rates.

## What Week 9 needs first

1. App (day 43): the Portfolio plan panel with `portfolio plan` (CLI and API), the Robustness tab reading `robustness_runs`, the Regime tab reading `regime compare`, and the pairs view (spread, z, legs).
2. Pairs in the leaderboard and in scans: `Signal.legs`, stored pair runs, and PBO over the pair candidates.
3. Paper trading (day 41) builds on `portfolio/allocator.py`. Every plan already passes `check_caps`; the order generator should reuse it.
4. Chronos (13) and the sentiment voter (35), deferred from day 39, plus the indicator scorecard (6.2.5).
5. Before trusting any statistic: one real download per market, DSR and PBO checked against published examples, and the ADF p-values checked against statsmodels on a machine that has it.

Skipped or not checked: everything listed under "Not verified". The main risk is that every number in this report comes from synthetic data and hand-written statistical code with no external reference check.
