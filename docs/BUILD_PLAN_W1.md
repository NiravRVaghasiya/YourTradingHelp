# TradeOS Week 1 build plan (spec v2.2, section 12)

Spec: `tradeos-audit/TradeOS_Spec_v2.2.md`. Decisions D1-D13 are built as accepted.
Paper-only; no live trading code path; no network calls in tests (fixtures only).

## Exit criteria (copied from spec section 12, Week 1)

> `tradeos backtest SPY --strategies sma_cross@20_50` prints metrics against buy-and-hold, and all look-ahead tests pass.

Plus the spec's per-day deliverables below must exist and be tested.

## Day by day

| Day | Spec deliverable | What I build |
|---|---|---|
| 1 | Repo skeleton, `core/schemas.py` with timeframe-aware bars, config loader, DuckDB store, `synthetic` adapter, session calendars | Layout per section 4 (all packages, `config/*.yaml`, pyproject, README, `.gitignore`, `.env.example`, tests skeleton). `core/enums.py`, `core/schemas.py` (section 5, UTC-only instants), `core/ids.py` (deterministic ids). `core/config.py` (section 9 models, cross-field validation, secrets-in-YAML refusal, config hash). `core/clock.py` (XNYS, FX, crypto, `cme_globex` calendars; `close_ts`; session windows with DST; visibility rule; scan instants). `data/store.py` (all section 7 tables, engine file lock = single writer, upsert, canonical view, write-once splits, job recovery). `data/synthetic.py`. |
| 2 | `yahoo` and `stooq` adapters, ingest validation, `fetched_at` and `is_final` finality, `tradeos fetch` | `data/base.py`, `data/yahoo.py` (yfinance, optional extra, lazy import, injectable downloader), `data/stooq.py` (CSV, injectable HTTP), `data/ingest.py` (validation, in-progress bar drop, `close_ts`, finality), `data/fetch.py` (incremental fetch from `max(ts) - 5d`, adjustment-factor refetch, fallback). CLI `init`, `fetch`. |
| 3 | Indicator contract and registry; `core` pack (~20) with reference and causality tests | `features/base.py`, `registry.py`, `pipeline.py` (FeatureStore with per-run cache), `core` pack of 22 indicators. Tests: independent reference implementations, warmup contract, hypothesis prefix-invariance for every causal indicator. |
| 4 | Strategy ABC, registry, strategies 1-3, prefix-invariance harness | `strategies/base.py`, `registry.py`, `sma_cross`, `macd_cross`, `donchian`. Harness: prefix invariance, shuffle-future, state start offset, output contract, reason numbers in evidence. |
| 5 | Backtest engine (fills, costs, stops), metrics, buy-and-hold benchmark, golden test | `backtest/costs.py` (`equity` model), `engine.py` (decision at close t, fill at open t+1, ATR stop overlay, D10 gap fills, D11 lockout), `metrics.py`, benchmark, persistence to `backtest_runs/trades/equity_curves`, write-once `backtest_splits`. CLI `backtest`, `strategies list`, `indicators list`. Golden metrics test. |

Review step after each day: re-read the diff against the spec section and log deviations in `DEVIATIONS.md`.

## Deferred (and why)

| Item | Why | Lands |
|---|---|---|
| Walk-forward splitter, validation/OOS slices, purge | Spec Day 7 | Week 2 |
| `tradeos backtest` reports one full-history run (`slice=full`); `split_date` is stored but unused | Needs the splitter | Week 2 |
| Short side, borrow costs, `allow_short=true` in the engine | `shorts.py` is a Week 8 item; shorting without borrow would misprice | Week 8 (engine raises) |
| Intraday backtests, `eod_flat`, `skip_open_bars` | Not in Week 1 strategies (all daily) | Week 6-7 (engine raises on non-1d) |
| Cost models other than `equity` | Market cost models are days 26-27 | Week 6 (raise `NotImplementedError`) |
| 1w and 1M `close_ts`, higher-timeframe alignment (`htf.py`), resampling | Day 6+ / `htf` is not a Week 1 deliverable | Week 2 |
| `pro`, `underrated`, `community` packs, normalization, redundancy | Days 6-7 | Week 2 |
| Full L6 sizing, portfolio layer, `risk_free: fred_dtb3` | Weeks 3, 8 | later |
| CLI delegation to a running engine (API + `cli.token`) | No engine in Week 1 (API is day 10). The store takes the engine lock itself, and a held lock fails the command with the holder's pid. | Week 2 |
| Heavy deps (torch, lightgbm, hmmlearn, statsmodels, langgraph, fastapi, tauri) | Not needed in Week 1; disk is limited | their weeks |
| `yfinance` install | Optional extra, tested through a fixture downloader; no network in tests | optional |
| `tradeos demo`, `scan`, `serve` | Weeks 2+ | Week 2 |
| Profiles beyond a minimal `Profile` model + `profiles.yaml` | Full profile logic arrives with the strategies that need it (Weeks 6-7) | Week 6 |

## Checks run after each module
`pytest` for the module, then at the end `ruff check`, `ruff format --check`, `mypy --strict src/tradeos/core`.
