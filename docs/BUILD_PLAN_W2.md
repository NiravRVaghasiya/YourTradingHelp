# TradeOS Week 2 build plan (spec v2.2, section 12)

Same rules as Week 1: paper-only, no network or keys in tests, light dependencies, D1-D13 as accepted.
New dependencies (all small wheels): `lightgbm`, `scipy`, `fastapi`, `uvicorn`, `httpx` (FastAPI test client). No torch, no hmmlearn, no node.

## Exit criteria (copied from spec section 12, Week 2)

> `tradeos demo` runs end to end offline, and everything the app will need is available through tested API endpoints and WebSocket events.

## Day by day

| Day | Spec deliverable | What I build |
|---|---|---|
| 6 | Strategies 4-11; `pro` pack (adaptive MAs, Kalman, OHLC vol estimators, anchored VWAP, volume profile, RS) | Strategies `supertrend@10_3`, `rsi_extreme@14_30_70`, `bollinger_bounce@20_2`, `zscore_revert@20`, `roc@20`, `tsmom_12_1`, `atr_breakout@14_2`, `keltner_squeeze@20`, all through the Week 1 prefix/shuffle/offset harness. `pro` pack: KAMA + ER, Hull MA, Kalman local-linear trend, Parkinson / Garman-Klass / Rogers-Satchell / Yang-Zhang, EWMA vol, rolling VWAP, anchored VWAP (swing low / 52-week high / year start), volume profile (POC, VAH, VAL), RVOL, RS line and Mansfield RS. |
| 7 | Walk-forward splitter with purge, validation/held-out slices split at the stored `split_date`; `underrated` + `community` packs; redundancy report | `backtest/walkforward.py`: expanding/rolling blocks, purge, embargo, validation vs OOS labelling by `split_date` (D12). Walk-forward runner that carries engine state across blocks. `features/redundancy.py` (Spearman clustering at 0.85). `underrated`: Hurst (R/S on rolling window), variance ratio, Choppiness, rolling slope t-stat, permutation entropy, distance from 52-week high, Amihud, Ulcer index. `community`: ALMA, zero-lag EMA, Vortex, Fisher (causal), WaveTrend. |
| 8 | `lgbm_direction` with feature sets and category ablation, retraining, contributions as reasons, leakage test | Strategy 12 on LightGBM with the spec's label, fixed hyperparameters, 504-bar first fit, retrain every 21 bars, purge h+1, `pred_contrib` reasons, feature sets `core` and `core+pro`, category ablation helper, label-permutation leakage test (AUC 0.5 +/- 0.03). |
| 9 | Regime detector and combiner, `tradeos scan` | Rule-based `RegimeDetector` (YZ-vol top 20%, ADX/Choppiness, SMA50), `Combiner` (perf_weighted / equal_weight / regime_only, softmax, regime affinity, priors, redundancy cap, cold start, evidence gate), scan pipeline with deterministic `scan_id`, `tradeos scan`, `tradeos demo` (offline). |
| 10 | FastAPI routes, job runner, WebSocket event bus, OpenAPI -> TypeScript types, API tests | FastAPI app with the Week 2-relevant routes of 8.2 (health, status, bars, indicators, profiles, watchlist, strategies, signals, scan, scans, backtest, backtest/{id}, leaderboard (basic), regime, jobs), thread-based job runner holding the single writer, `/ws` event bus with `job.progress/done/failed`, `signal.new`, `signal.changed`, token auth, `tradeos serve`. OpenAPI schema is exported to `web/openapi.json`. |

Review after each day: re-read the diff against the spec section; log deviations in `docs/DEVIATIONS.md`.

## Deferred (and why)

| Item | Why | Lands |
|---|---|---|
| OpenAPI -> TypeScript type generation (`openapi-typescript`) | Needs node/npm, not installed; the OpenAPI JSON is exported and tested for stability | Week 4 (web app) |
| Process pool for CPU-heavy jobs | Week 2 jobs run in the engine process on a thread pool (single DuckDB writer is preserved); the pool needs Arrow/Parquet hand-off | Week 3-4 if profiling demands |
| HMM detector (`regime_hmm.py`), `regime compare` | Day 36-37 in the spec; needs hmmlearn | Week 8 |
| Routes for briefs, agents, LLM, paper, pairs, portfolio, news, XTB, settings PUT, secrets, auth | Their layers do not exist yet | Weeks 3-9 |
| Stats (bootstrap, DSR, PBO), robustness grid | Day 35/36 | Week 8 |
| Remaining `pro`/`underrated`/`community` indicators not listed above (GARCH, FRAMA, Ehlers filters, Hilbert, KST, etc.) | Time budget; none is needed by Week 2 strategies or the exit criterion. The scorecard (day 21) needs them later. | Week 3+ |
| `all_causal` LightGBM feature set, Brier/calibration evals | Calibration is section 11.3.1 (strategy eval) | Week 8 |
| Strategies 13-35 | Their own days | later |
| Persisting walk-forward OOS Sharpe history for the combiner as a table | Computed in memory per scan from walk-forward blocks | Week 3 |
