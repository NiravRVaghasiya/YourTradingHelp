# Week 1 report (spec v2.2, section 12)

Status: **Week 1 complete.** Exit criteria PASS. 237 tests pass (about 50 s), `ruff check`, `ruff format --check` and `mypy` (strict on `core/`) are clean. Repo: `tradeos/`, local git only, no remotes, nothing pushed.

## What was built

| Day | Deliverable | Where |
|---|---|---|
| 1 | Layout per section 4 (all packages), `config/*.yaml` (`tradeos.yaml` verbatim from section 9), pyproject, README, `.gitignore`, `.env.example` (placeholders only) | repo root, `config/` |
| 1 | Core contracts with UTC-only instants; deterministic ids (`scan_id`, run ids, frame/config hashes) | `core/schemas.py`, `enums.py`, `ids.py` |
| 1 | Config loader and validation: all of section 9 typed, `scan_delay_min*60 >= finality_s` check, loopback bind outside hosted mode, secrets-in-YAML refusal, config hash | `core/config.py` |
| 1 | Calendars (XNYS with half days, FX 17:00 New York, crypto UTC, `cme_globex` per D5), `close_ts`, 4h grids, FX/crypto sessions with DST, visibility rule, scan instants (D6) | `core/clock.py` |
| 1 | DuckDB store: all 32 section 7 tables, engine file lock (single writer), idempotent bar upsert, `bars_canonical`, one-source-per-window reads, adjusted prices, write-once `backtest_splits`, jobs left running marked failed, deterministic scan rows | `data/store.py`, `data/lock.py` |
| 1 | `synthetic` adapter (seeded GBM with regime switches, calendar aware) | `data/synthetic.py` |
| 2 | `yahoo` (yfinance, optional extra, injectable downloader, 3 retries with backoff) and `stooq` (CSV) adapters | `data/yahoo.py`, `data/stooq.py` |
| 2 | Ingest: mapping to UTC open and `close_ts`, in-progress bar drop, `fetched_at` and `is_final` (D4), validation and gap warnings | `data/ingest.py` |
| 2 | Incremental fetch (`max(ts) - 5 days`), full refetch on adjustment-factor change, primary/fallback; CLI `init`, `fetch` | `data/fetch.py`, `cli.py` |
| 3 | Indicator contract (warmup and output enforcement), registry with discovery, FeatureStore (compute once, refuses `causal=False`); `core` pack of 22 indicators: SMA, EMA, MACD, ADX/DI, Donchian, Supertrend, Aroon, RSI, ROC, Stochastic, StochRSI, Williams %R, CCI, z-score, ATR, Bollinger, Keltner, realized vol, OBV, A/D, CMF, MFI | `features/` |
| 4 | Strategy ABC, `@register`, key parsing (`sma_cross@20_50`), strategies 1-3 (`sma_cross`, `macd_cross`, `donchian`), `to_signals`; prefix-invariance harness | `strategies/`, `tests/property/harness.py` |
| 5 | Backtest engine: decision at close t, fill at open t+1, fees and slippage, ATR stop/target overlay (D1), gap fills (D10), stop wins ties, lockout (D11); metrics; buy-and-hold benchmark; runner persisting to `backtest_runs`, `backtest_trades`, `equity_curves`, `backtest_splits`; CLI `backtest`, `strategies list`, `indicators list`; minimal profiles | `backtest/`, `profiles/` |

## Exit criteria

| Criterion | Result | Evidence |
|---|---|---|
| `tradeos backtest SPY --strategies sma_cross@20_50` prints metrics against buy-and-hold | **PASS** | `docs/exit_criterion_output.txt` (after `tradeos init` and `tradeos fetch --symbols SPY --source synthetic`). Strategy vs buy-and-hold: CAGR 0.04% vs -11.61%, Sharpe 0.04 vs -0.37, max drawdown -5.12% vs -81.32%, 27 trades, excess CAGR and Sharpe printed. Also asserted in `tests/integration/test_cli_backtest.py`. Synthetic bars were used: no network was touched. A real Yahoo run needs `pip install -e ".[yahoo]"` and a connection. |
| All look-ahead tests pass | **PASS** | 44 indicator tests (`tests/property/test_indicator_causality.py`): prefix invariance and shuffle-future for all 22 indicators. 16 strategy tests (`test_strategy_lookahead.py`): prefix invariance, shuffle-future, state start offset (`warmup()+250`) and reason-numbers-in-evidence for the 3 strategies. Engine equity prefix test (`test_engine.py::test_equity_is_prefix_invariant`). Decision time and visibility: `test_clock.py`, `test_store.py`. |

Test count by area (237 total): property 60, unit 160, integration 7, golden 1 (plus 9 parametrized cases counted inside the groups above). Run: `.\.venv\Scripts\python -m pytest` gives `237 passed`.

Other spec section 11 items covered in Week 1: indicator warmup contract, reference tests against independent slow implementations, session/DST windows, scan instants across US and EU clock changes, costs (zero-edge daily trader loses about the expected fees), stops and gaps (fill at stop-open, target not better open, stop wins, stop on entry bar, lockout), golden metrics (`tests/golden/sma_cross_20_50.json`, regenerate deliberately with `python -m tests.golden.golden_case`).

## Deviations

24 recorded in `docs/DEVIATIONS.md` (spec not edited). The ones that matter most: naive-UTC `TIMESTAMP` columns; one data source per read window; every output of an indicator is masked until `warmup()`; `donchian@20` exit channel = `n // 2`; a target exit also triggers the lockout; pandas pinned below 3.

## Deferred (per `docs/BUILD_PLAN_W1.md`)

Walk-forward splitter and validation/OOS slices (backtests run `slice=full`; `split_date` is stored write-once but unused); short side and borrow costs (engine refuses `allow_short`); intraday backtests and `eod_flat`; cost models other than `equity`; `1w`/`1M` close times and HTF alignment; `pro`, `underrated`, `community` packs; CLI delegation to a running engine; `tradeos demo/scan/serve`; heavy dependencies (none installed). `yfinance` is not installed: the Yahoo adapter is tested through a fixture downloader only, so its live behaviour is unverified.

## Environment

Project-local venv `tradeos/.venv` (about 280 MB): duckdb, pydantic, pandas 2.3, numpy, pyyaml, typer, exchange_calendars, pytest, hypothesis, ruff, mypy. pip cache purged (`pip cache purge`); `__pycache__` is git-ignored. C: had about 14 GB free at the end.

## What Week 2 needs first

1. Day 6 strategies 4-11 and the `pro` pack, then day 7 walk-forward splitter: it needs the engine to run per test block and the stored `split_date` to define validation vs out-of-sample. The engine's signature (bars, signals, costs, params) is already block-friendly; the state (open position, lockout) must be carried or reset per block, which needs a decision.
2. Resampling and `close_ts` for `1w`/`1M` (needed by weekly strategies 19, 28 and the HTF join) and `htf.py`.
3. A stable API surface for day 10: the store and runner are synchronous and single-process, so the job runner should wrap `run_symbol` and hold the engine lock for the process lifetime (`Store.open(port=...)` already writes the port into `engine.lock`).
4. Decide the unresolved `risk_free: fred_dtb3` and `slippage_model: estimated` (needs Corwin-Schultz, a `pro`/`underrated` indicator); both currently raise `NotImplementedError`.
5. Run the Yahoo adapter once against the real service (`pip install -e ".[yahoo]"`) to confirm column shapes; the fixtures follow current yfinance output but are recorded by hand.

Risks: the golden metrics depend on pandas/numpy float behaviour (tolerance 1e-9 relative); synthetic buy-and-hold is strongly negative on this seed (regime parameters), so the "beats buy-and-hold" comparison here says nothing about real markets.
