# Build plan, Week 8 (spec v2.2, section 12 "Week 8: Advanced strategies, statistics and portfolio")

Part 1 (sidecar start-up) is done and documented in `docs/STARTUP_FIX.md`.

## Exit criteria (copied from the spec)

`tradeos portfolio backtest --profile swing_equity` runs walk-forward with every cap respected.
`tradeos regime compare` reports a winner. The leaderboard shows confidence intervals, Deflated
Sharpe, PBO and trust badges, and the random-walk test gives the robust badge to 5% of strategies
or fewer.

## Days

| Day | Spec deliverable | What I build | Commit |
|---|---|---|---|
| 36a | Short side: per-profile shorting, borrow costs, eligibility, short sizing (6.6.1, 6.5) | Engine handles signed positions (stops and targets mirrored, flips, eod, lockout generalised); cost models get short carry (equity borrow, FX `swap_short`, CFD financing, crypto funding or margin borrow); equity short eligibility (dollar volume, price, hard-to-borrow); short sizing includes borrow; strategies 25, 31, 33 SELL legs; FX P&L decision (non-USD quote refused); walk-forward blocks counted in days for intraday profiles | yes |
| 36b | Statistics: bootstrap CIs, Deflated Sharpe, PBO, trust badge, robustness grids, heatmaps, smoothness; Auditor wiring; scorecard and leaderboard columns | `stats.py`, `robustness.py`, `leaderboard.py`, indicator scorecard (6.2.5), API and leaderboard UI columns, Auditor inputs; random-walk badge test | yes |
| 36c | Hand-off: 19 and 20 on the real benchmark | `high52` and `trend_template` use `rs_sector`; tests re-baselined | yes |
| 37 | Pairs trading (34) | `strategies/statarb/pairs_coint.py`: screen (Engle-Granger, ADF, half-life, correlation), OLS and Kalman hedge, spread z-score, two-legged backtest with both legs' costs and borrow, pair breaks; causality tests | yes |
| 38 | HMM regime detector | `ensemble/regime_hmm.py`: own Gaussian HMM (EM) and own forward recursion, Hungarian matching, label rule, hysteresis; `tradeos regime compare` and promotion rule; causality test | yes |
| 40 | Portfolio layer and backtest | `portfolio/allocator.py` (inverse-vol, risk parity on Ledoit-Wolf, clusters, sector caps, vol target, turnover), `portfolio/portfolio_bt.py`, `tradeos portfolio backtest`; tests | yes |
| 39 | Chronos band, sentiment voter | See "Deferred" | no |

## Deferred, and why

* **Day 39 (Chronos band, strategy 35 sentiment voter):** Chronos needs a model download and torch,
  which are excluded from the desktop build and cannot be fetched under this task's no-network
  rule. The sentiment voter's evidence gate depends on months of stored sentiment and outcomes that
  do not exist on synthetic data. Neither is in the Week 8 exit criteria. Left for a later session
  with network access; logged in the deviations.
* **Week 9 (paper trading, Alpaca, app tabs for Portfolio plan, Paper, Robustness, Regime):** not
  started. Week 8 adds only the leaderboard statistics columns that the exit criteria name, and
  the CLI and API for the new features.
* New dependencies (`hmmlearn`, `statsmodels`, `scikit-learn`) are not installed: they are not
  declared, and `hmmlearn` needs a C compiler on Windows. The HMM, the ADF and Engle-Granger tests
  and Ledoit-Wolf are written with numpy and scipy (deviation entries).

## Method

Small commits per row; relevant tests after each; the full Python suite, ruff, mypy, tsc, ESLint,
Vitest and Playwright before the last commit; diff review against the spec; deviations numbered
from 129; the spec is not edited.
