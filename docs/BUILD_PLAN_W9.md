# Build plan, Week 9 (days 41-45, spec v2.2 section 12)

Spec sections: 6.10 (paper trading), 8.1 (engine lock, CLI), 8.2 (API), 8.3 (app), 11.2.1 (paper
guard tests), 12 (Week 9), 6.2.5 (scorecard). Start: Week 8 report, commit `b74366e`.

## Hard rules for paper trading (from the task, restated)

- Alpaca PAPER endpoints only. The adapter parses the URL (https, host equals `paper-api.alpaca.markets`
  exactly, no userinfo, default port). A live URL or a live-key shape (`AK...`) is refused in
  the adapter, in config validation and in tests. Environment base-URL overrides are ignored.
- No live-trading code path. No real keys anywhere. Tests use fake keys (`PK...`).
- Every broker call goes through an injectable transport and is tested against a fake Alpaca
  server (accept, reject, 422 duplicate id, timeout then retry, partial fill, cancel, market closed).
- An order is placed only when `paper.enabled`, the profile's `paper_enabled`, the profile is
  listed in `paper.profiles`, the paper session is started (`running`), no kill is tripped and
  no `kill.flag` exists. With no keys configured nothing opens a socket (tested).

## Days

| Day | Deliverable (spec) | Plan | Exit evidence |
|---|---|---|---|
| 41 | Local broker, safety guard, limits, kill switch with `engine.lock`, `kill.flag` and CLI kill order, order generation from the portfolio plan with deterministic `scan_id` and `client_order_id`; paper tests | `portfolio/plan.py` (plan after each scan, stored in `portfolio_plans`, `portfolio plan` CLI, `GET /portfolio/plan`, `portfolio.plan` event). `paper/` package: `types`, `guard`, `state` (paper_state + `kill.flag`), `broker` protocol, `local_broker` (JSON ledger, cost model of the backtest), `orders` (write-ahead, ids, reruns, stale), `engine`, `reconcile`. CLI `paper start/stop/status/kill/reset`. | unit and integration tests, `docs/week9_paper_session_output.txt` |
| 42 | Alpaca paper adapter, reconciliation, tracking and decay, alerts | `paper/alpaca_paper.py` with injected transport and retry; `tests/fake_alpaca.py`; `paper/tracking.py` (tracking error, slippage, decay flags); alerts through the existing channels plus `paper.*` events | fake-server tests; no-keys-no-network test |
| 43 | App: Portfolio plan panel, Paper trading app, Robustness / Portfolio / Regime tabs, leaderboard statistics columns, pairs view, Settings sections; e2e | New API routes (`routes_w9.py`): robustness, portfolio backtest, regime compare, pair series, paper. New screens and panels. Playwright specs. | Vitest, Playwright, tsc, ESLint |
| 44 | macOS/Linux builds and smoke tests, signing steps; full regression | **Deferred**: no macOS or Linux machine, no toolchain, and the desktop shell is not to be compiled. I write the signing steps and the release checklist, and run the full regression on this machine. | `docs/RELEASE_CHECKLIST.md` |
| 45 | Final eval reports, README, demo video, release v1.0.0 | README rewrite (architecture diagram, install guides, keys guide, results from the synthetic eval), final eval re-run on synthetic data, release checklist. **Not done**: demo video, screenshots of all 7 apps on real data, installers, checksums, publishing `v1.0.0` (no remote, no installers, exit criteria not all met). No tag is created. | `docs/WEEK9_REPORT.md` |

## From the Week 8 hand-off

- Pairs in the leaderboard: pairs are listed in the Leaderboard app with their screen statistics
  (spec 8.3.4) and a pairs view in Ticker view (spread, z, legs). Pairs as scan signals
  (`Signal.legs`) and pair runs in the stored leaderboard: **deferred** (the spec does not list them for Week 9).
- Chronos band (13) and sentiment voter (35): **deferred**. Chronos needs torch and a model download; the
  voter's evidence gate needs sentiment history.
- Indicator scorecard (6.2.5): built only after everything above is green, validation slice only; otherwise deferred.

## Exit criteria (spec section 12, Week 9)

1. Full regression passes (every suite in section 11): run on this machine.
2. Installers on all 3 operating systems: **cannot be met here** (see day 44).
3. A paper session on the local broker runs a full simulated week of demo data with zero
   reconciliation mismatches; the kill switch works from the app and from the CLI.
4. `v1.0.0` published: **cannot be met here**.

## Method

Small tested commits; tests after each change; the full suite (about 25 minutes) runs in the
background at the end of days where feasible and before the last commit. Deviations continue at 145.
The spec is not edited.
