# Week 9 report: paper trading, app completion and release, days 41-45 (spec v2.2, section 12)

Status: **Days 41, 42 and 43 are built and tested on synthetic data and against a fake Alpaca server. Day 44
(macOS and Linux builds, signing) and day 45's release items (demo video, installers, checksums, `v1.0.0`)
could not be done here and are not done.** The exit criteria "Full regression" and "Paper trading" pass; "Installers"
and "Release" fail, and cannot pass on this machine. Nothing was fetched from a live provider, no key exists anywhere,
and not one request left this machine for Alpaca. Plan: `docs/BUILD_PLAN_W9.md`. Deviations 145-158. Local git `main`
(no remote), nothing pushed, no tag created.

## Exit criteria (spec section 12, Week 9)

| Criterion | Result | Evidence |
|---|---|---|
| **Full regression:** every test suite in section 11 passes | **PASS on this machine** (synthetic data; see "Checks at the end") | `pytest tests` (full suite, `-o addopts=""`): **1248 passed**, 2 warnings, 2444 s (it shared the machine with other work for part of the run). Playwright: 17 passed (including the 2 screenshot tests and 5 new Week 9 tests) |
| **Installers:** they install and launch on all 3 operating systems | **FAIL (not built)** | No installer exists for any system. No macOS or Linux host, no MSVC linker, no Rust build, the desktop shell is not to be compiled here (`docs/DESKTOP_BUILD_REPORT.md`, deviation 157). The signing steps and per-system smoke tests are written in `docs/RELEASE_CHECKLIST.md` |
| **Paper trading:** a paper session on the local broker runs a simulated week of demo data with zero reconciliation mismatches | **PASS** | `docs/week9_paper_session_output.txt`: 5 sessions, 2 filled orders, 0 mismatches. `tests/integration/test_paper_week.py` (7 tests): zero mismatches, rerun of every scan places no second order, tracking report, kill flattens the account |
| The kill switch works **from the app** | **PASS** | Playwright (`web/e2e/week9.spec.ts`): the switch is in the top bar and on the Paper trading screen, asks first ("No, keep trading" changes nothing), then trips, blocks Start, and Reset clears it. `tests/integration/test_api_w9.py::test_paper_session_through_the_api` (start, kill, blocked start, reset) |
| The kill switch works **from the CLI** | **PASS** | `tests/integration/test_paper_cli.py` (4 tests): kill with no engine (flag, flatten, database row, blocked start, reset), and kill with a **hung engine** (lock held, no answer): `kill.flag` written, positions flattened, `Store.open` patched to fail so the test proves the database is never opened, other data commands refuse and name the pid, and the next engine start records the kill from the flag |
| **Release:** `v1.0.0` is published | **FAIL (not done)** | No remote, no installers, no real-data run, no demo video (deviation 158). No tag was created |

## Day 41-45 deliverables

| Day | Deliverable | Result | Evidence |
|---|---|---|---|
| 41 | Local broker, safety guard, limits, kill switch with `engine.lock`, `kill.flag`, CLI kill order | **PASS** | `paper/local_broker.py`, `guard.py`, `state.py`, `engine.py`, `factory.py`, `cli_w9.py`. `tests/integration/test_paper_engine.py` (16), `test_paper_cli.py` (4) |
| 41 | Order generation from the portfolio plan, deterministic `scan_id` and `client_order_id` | **PASS** | `portfolio/plan.py` writes `portfolio_plans` after every scan (`pipeline.py`), `portfolio plan` CLI, `GET /portfolio/plan`, `portfolio.plan` event. `paper/orders.py`: id = hash(profile, scan, symbol, side, intent, seq); rerun of a `scan_id` only resends `pending` rows (D8); `stale` orders are not sent. Tests: ids differ by intent and seq, rerun adds no row, past-open and too-old orders become `stale` |
| 42 | Alpaca paper adapter (paper URL only) | **PASS against a fake server** | `paper/alpaca_paper.py` with an injected transport; `tests/fake_alpaca.py`; `tests/unit/test_paper_guard.py` (28), `tests/integration/test_paper_alpaca.py` (13). Never run against the real service (deviation 151) |
| 42 | Reconciliation, tracking, decay flags | **PASS (decay on synthetic returns only)** | `paper/reconcile.py`, `paper/tracking.py` (shadow book, tracking error, slippage, decay after 2 checks in a row; deviation 153) |
| 42 | Paper alerts and notifications | **PASS (channels, not real services)** | fills, rejections, kill trips and the 5-minute flatten alert go through the configured alert channels and the `paper.order`, `paper.fill`, `paper.kill` WebSocket events. Native desktop notifications need the shell, which is not built |
| 43 | Portfolio plan panel; Paper trading app; Robustness, Portfolio and Regime tabs; leaderboard statistics columns; pairs view; new Settings sections; end-to-end tests | **PASS** | Playwright `week9.spec.ts` (5 tests) and the earlier suite. The leaderboard statistics columns (CI whisker, DSR, PBO, Trust) were already built in Week 8 and are checked by the keyboard test |
| 43 (hand-off) | Pairs in the leaderboard and the Ticker view | **Partly** | Listed with screen statistics on the Leaderboard and drawn in Ticker view. **Not** scan signals (`Signal.legs`) and not rows of the stored strategy leaderboard (deviation 155) |
| 43 (hand-off) | Indicator scorecard (6.2.5) | **PASS (synthetic)** | `features/scorecard.py`, `tradeos indicators score`, `GET`/`POST /indicators/scorecard`, Leaderboard tab; `tests/unit/test_scorecard.py` (3: planted predictor found, noise not, uniqueness removes what the core pack explains, no dependence on later rows). Deviation 156 |
| 43 (hand-off) | Chronos band (13), sentiment voter (35) | **Deferred** | Chronos needs torch and a model download; the voter needs sentiment history. Same reasons as Week 8 (deviation 144) |
| 44 | macOS and Linux builds, signing, full regression | **Regression done; builds deferred** | See the exit-criteria table. `docs/RELEASE_CHECKLIST.md` |
| 45 | Final eval reports, README, demo video, release | **README, evaluation re-run and checklist done; video and release not done** | `README.md` (architecture diagram, 7 apps, install table for 3 modes and 3 systems, keys guide, results), `docs/RELEASE_CHECKLIST.md`. The evaluation re-run is the synthetic paper week above and the Week 7 and 8 outputs, which were not re-run |

## Paper-trading safety: what each rule is tested by

| Rule (spec 6.10, 11.2.1) | Test |
|---|---|
| Adapter refuses any non-paper URL | `test_every_non_paper_url_is_refused` (14 URLs: live host, http, look-alike hosts, `@` tricks, user info, port, path, query, whitespace, empty) |
| Live-key shapes refused | `test_live_or_odd_key_shapes_are_refused` (`AK...`, `CK...`, empty, lower case, short, prefixed) |
| Base-URL environment overrides ignored; no `base_url` or key setting in config; no live URL in the code | `test_environment_base_url_overrides_are_ignored`, `test_config_has_no_base_url_setting_and_no_keys`, `test_no_live_trading_url_appears_in_the_code` |
| **No keys, no network call** | `test_with_no_keys_nothing_touches_the_network` (sockets and `urlopen` patched to fail), `test_no_keys_no_network_for_the_engine_path`, `test_alpaca_without_keys_builds_no_broker_and_touches_no_network` (whole API app, non-loopback connects fail the test) |
| Nothing orders unless enabled and started | `test_nothing_is_sent_unless_every_switch_is_on` (session not started, `paper.enabled` false, profile not listed, `paper_enabled` false: no row, no broker order) |
| Kill flattens and blocks new orders; survives a restart | `test_kill_flattens_blocks_new_orders_and_survives_a_restart`, Alpaca `test_kill_cancels_open_orders_and_flattens` |
| Crash during the flatten cannot resume trading | `test_a_crash_during_the_flatten_cannot_resume_trading` (flatten raises after `kill_tripped` is written; a restarted engine sends nothing; `recover()` finishes the flatten) |
| **Crash between send and status** | `test_a_pending_row_is_resent_and_never_duplicated` (local) and `test_crash_between_send_and_status_adopts_the_order_and_sends_nothing_twice` (Alpaca: no second POST) |
| 422 duplicate after a timeout counts as success, not a broker error | `test_timeout_after_the_server_applied_the_order_gets_422_and_counts_as_success` (the order was applied, the response lost; the retry gets 422; one order at the broker; error count 0) |
| Timeout before the server sees it is retried | `test_timeout_before_the_server_sees_it_is_retried` |
| One rejected order (4xx, 422 other than duplicate, market-on-open refused) is not a broker error | `test_one_rejected_order_is_not_a_broker_error`, `test_a_422_validation_error_is_a_rejection_not_a_broker_error`, `test_market_closed_refusal_of_a_market_on_open_order_is_a_rejection` |
| 3 consecutive broker errors trip the switch; the count survives a restart; a successful call resets it | `test_three_consecutive_broker_errors_trip_the_switch_and_the_count_survives_a_restart`, `test_a_successful_call_resets_the_error_count` |
| Partial fill | `test_partial_fill_updates_positions_and_keeps_the_order_open` |
| Retry under the same id with other parameters is `order_conflict`, the existing order is kept | `test_a_retry_with_different_parameters_is_an_order_conflict` |
| Each limit trips the switch (orders per day, open positions, daily loss) | `test_each_limit_trips_the_switch`, `test_daily_loss_limit_trips_the_switch` |
| Reconciliation mismatch trips the switch | `test_a_reconciliation_mismatch_trips_the_switch` |
| Stale data: 2 overdue closes needed, weekends and holidays never count | `test_stale_data_needs_two_overdue_closes_and_ignores_weekends` |
| Reset only when reconciled and flat | `test_reset_is_refused_when_the_account_is_not_flat` |
| Kill is per broker account; `kill.flag` taken at the next start | `test_kill_flag_written_by_the_cli_is_taken_at_the_next_start` |
| Symbols off the watchlist never trade | `test_paper_symbols_outside_the_watchlist_never_trade` |
| Local fills equal the backtest's fills | `test_a_session_fills_at_the_next_open_with_backtest_costs_and_reconciles` (fill price and fee equal `buy_price` and `fee` of the same cost model). Equality of the whole equity curve is **not** claimed (deviation 147) |

## Deviations

Entries 145-158 in `docs/DEVIATIONS.md`. The main ones:

- An order needs `paper.enabled`, the profile's `paper_enabled`, a listing in `paper.profiles`, a started session and no kill (145).
- One paper account is shared by the paper profiles, equity is split equally, and start-of-day equity is the last earlier snapshot (146).
- The local broker starts with 100,000, trades whole shares sized at the scan bar's close, and keeps its own JSON ledger (147).
- Portfolio backtest and regime-compare results are kept in the job's `result_ref` (148). `paper_events` has four more types (149).
- Every failed broker operation counts as a broker error, so one bad `after_scan` can add several (150).
- The Alpaca adapter was written from documentation and tested against a fake server only (151).
- The Regime tab draws the bands on the symbol's price, not on an equity curve (154). Pairs are not scan signals (155).
- The scorecard is measured on the validation slice only (156). macOS, Linux and `v1.0.0` are not done (157, 158).

The spec was not edited.

## Spec review of the diff

- 6.10 Safety guard: the URL is parsed (https, host equal to `paper-api.alpaca.markets`, no user info, port or query); the adapter has no other base URL; environment overrides are ignored; no live code path exists. **Reviewed against the spec text line by line.** The one reading I chose: `paper.profiles` is also required (145).
- 6.10 Kill switch: `kill_tripped` is written (file, then database) before anything is cancelled or flattened; per account; automatic on limits, on `max_broker_errors` consecutive failed operations (not on a single rejection or a 422 duplicate) and on stale data; reset needs reconciliation and a flat account and records `reset_by`; the CLI kill follows the three steps of 8.1 (flag, broker without the database, record later).
- 6.10 Lifecycle: write-ahead `pending`, look up before sending, 422 means success, reconcile before sending after a crash, reruns never add orders, stale orders are not sent, conflicts are logged.
- 6.10 Tracking: tracking error, slippage against the model, decay on 126 bars twice in a row. The per-strategy attribution of paper P&L that feeds the decay check is **not built** (153).
- 8.1 Engine lock: the paper CLI follows it. The other data commands (`scan`, `fetch`, `backtest`...) still fail while an engine holds the lock instead of being sent to the engine through the API (this was already so in Weeks 2 to 8); only `paper` delegates.
- 8.3 Apps: all 7 exist. The workspace is not dockable (`dockview` was dropped in Week 4, deviation 77).
- Not reviewed against the spec because it does not exist: a live-trading path (by design).

## Not verified

- Alpaca's real behaviour: endpoint paths, field names, the duplicate-id message, how `opg` orders are refused outside the window, rate limits. Everything is from public documentation and my fake server.
- Any real fill. The local broker fills at the stored bar's open with modelled costs; no real slippage, partial fill or rejection was ever seen.
- The 126-bar decay check with real strategy P&L (a week has 5 bars).
- Reconciliation, kill and flatten against a broker that is slow, rate-limiting or half-down.
- The paper module in a long-running engine over several real sessions: the scheduler hook (`after_scheduled_scan`) is exercised only by direct calls.
- A saved config change replaces the paper engine and stops the session (by design, 145); not tested through the browser.
- The desktop shell, macOS and Linux (nothing was built), and the hosted mode.
- Any screenshot on real data. The screenshots in `docs/screens/` are of the synthetic demo.

## Checks at the end

| Check | Result |
|---|---|
| `pytest tests` (full suite, including `test_desktop_smoke.py` and the generated-API-file drift tests) | **1248 passed, 0 failed**, 2 warnings, 2444 s (Week 8: 1166 passed). Run on the final Python code (commit `a4b0a73`) |
| `ruff check .`, `ruff format --check .` | clean (325 files) |
| `mypy src` | no issues in 197 files (it found 32 errors in new code during the week; all fixed) |
| `tsc --noEmit`, `eslint .` | clean |
| `vitest run` | 29 passed |
| `playwright test` (Edge, `E2E_SHOTS=1`) | **17 passed**, 0 skipped. An earlier run failed 2 tests (the kill confirmation was covered by the page, fixed with a fixed-position dialog; a settings check that passed on rerun with an added mid-test check, cause not isolated: possibly a race between the first save and the read) |
| New tests this week | 3 Python unit files and 5 integration files for paper trading, the plan, the API and the scorecard (80 tests), 5 Playwright tests |
| C: free | 9.80 GB at the end (9.91 GB at the start) |

## Final project-level section

### Every spec section: built, partly built, deferred

"Built" means code and tests exist and ran on this machine on synthetic data or fixtures. Almost nothing has run on real data (next list).

| Spec section | State | Notes |
|---|---|---|
| 1 Overview (goals, non-goals, audience) | Built | Paper-only rule enforced in code (6.10) |
| 2 Tech stack | **Partly** | Replaced or absent: LangGraph (small executor), statsmodels and hmmlearn (numpy code), argon2 (scrypt), torch and Chronos, LiteLLM backend |
| 3, 3.1 Architecture and pipeline | Built | Scheduler tested with injected time, never across a real close |
| 4 Repository layout | Built, with renamed modules | `docs/DEVIATIONS.md` |
| 5 Core data contracts | Built | `Signal.legs` exists but no scan emits it |
| 6.1 L1 Data | **Partly** | Adapters (Yahoo, Stooq, ccxt, Dukascopy, Alpaca data, FRED, EIA, EDGAR, FINRA, CFTC, Shiller) written and tested on fixtures only; none ran live. Weekly and monthly scheduling not built |
| 6.2 Indicator library (6.2.1-6.2.4, 6.2.6) | **Partly** | 111 causal indicators of about 150 listed; the rest are named as deferred (114, 119). Prefix-invariance holds for every built one |
| 6.2.5 Scorecard | Built (Week 9) | Validation slice only; does not yet decide probation of community indicators |
| 6.2.7, 6.2.8 Style and market packs, data by style | **Partly** | Packs A-N built, some optional fundamentals and put/call sources not built; market data only from downloaded files |
| 6.3 Strategy registry | **Partly** | 32 registered strategies of 35. Pairs (34) is built with its own runner, CLI, API and app view, not as a registered strategy. Chronos (13) and sentiment voter (35) deferred |
| 6.3.1 LightGBM | Built | Fixed hyperparameters, purged walk-forward; the calibration gate is tested |
| 6.3.2 Chronos band | **Deferred** | Needs torch and a model download |
| 6.3.3 Pairs | **Partly** | See 6.3 |
| 6.3.4 Sentiment voter | **Deferred** | Needs sentiment history; the news and word-list scorer exist (6.8) |
| 6.4 Ensemble and regime | Built | Rules and a numpy HMM; the HMM "winner" on synthetic data is noise |
| 6.5 Backtest engine | Built | Walk-forward, held-out slice written once (D12), bootstrap, Deflated Sharpe, PBO, robustness grids. DSR and PBO were not checked against published worked examples |
| 6.6, 6.6.1, 6.6.2 Risk, shorts, portfolio | Built | Borrow and carry costs from config, not from a broker |
| 6.7 Output and alerts | Built | Channels (Telegram, Slack, email) never sent to a real service |
| 6.8 Agent layer (12 agents) | **Partly** | Small executor instead of LangGraph; the `llm` router and the LiteLLM backend are not built; every eval ran on fake model servers |
| 6.8.6 Model-agnostic LLM layer | **Partly** | Five native protocols, presets, routing, caps; no real provider was called |
| 6.9 Trading profiles | Built | 9 default profiles |
| 6.10 Paper trading | Built | Local broker run end to end; Alpaca adapter only against a fake server |
| 7 Storage | Built | Plus the additions in deviations 148-149 |
| 8.1 CLI | **Partly** | All commands exist; only `paper` is delegated to a running engine (the rest refuse while the engine holds the lock) |
| 8.2 REST and WebSocket | Built | OpenAPI and generated types are drift-tested |
| 8.3 The app | **Partly** | 7 apps built; no dockable workspace or saved layouts; some Ticker overlays missing (Chronos band, anchored VWAP, volume profile); no login screen for hosted mode (entry 90) |
| 8.4 Run modes | **Partly** | Local built and run; desktop = packaged engine only; hosted written, never run |
| 8.5 Desktop app (Tauri 2) | **Partly** | Sidecar packaged and measured (2.3 s start); the Rust shell was never compiled; tray, notifications, autostart, updater unwritten or unrun |
| 8.6 Hosted web | **Partly** | Auth, CSRF, TOTP, lock-out tested on a test client; Docker, Caddy, HTTPS never run |
| 9, 9.1 Configuration and keys | Built | Secrets refused in YAML; keys via environment, `.env` or keychain (keyring never run) |
| 10 Non-functional | **Partly** | Security rules tested (loopback, token, Host, Origin, traversal); performance targets only partly measured on synthetic data |
| 11.1-11.4 Tests, no-look-ahead, golden, calibration | Built | See "Checks at the end"; strategy evaluation on synthetic data states that it says nothing about real markets |
| 11.2.1 Portfolio, shorts, paper | Built | Except the published-example check for DSR and PBO |
| 11.5 Agent evaluation | **Partly** | Suites run on fake model servers only; no model quality was measured |
| 11.6 App tests | Built | Edge only; no accessibility audit tool |
| 12 Build plan, weeks 1-9 | **Partly** | Weeks 1 to 8 as reported; Week 9 days 41-43 done, days 44-45 partly (this report) |
| 13 Risks | n/a | Mitigations exist in code for look-ahead, overfitting, duplicate orders, paper-as-live |
| 14, 15, 16 Scope, glossary, open decisions | n/a | D1-D13 accepted as given |

### Everything that has never run against real data or real services

1. **Every market-data adapter**: Yahoo, Stooq, ccxt, Dukascopy (bi5 parser), Alpaca data, FRED, EIA, EDGAR, FINRA, CFTC, Shiller, news feeds. Parsers match documented formats and fixtures, nothing else.
2. **Every number in every report**: all backtests, statistics, pair screens, HMM fits, portfolio runs, scorecards, evaluations and the paper week used synthetic random walks or fixtures.
3. **Every LLM provider and model**: no cloud or local model was called; briefs, agent evals, costs and the model leaderboard come from fake servers and templates.
4. **The Alpaca paper API**: not one request was sent. Field names, error texts and order-type rules are from documentation.
5. **Alert channels**: Telegram, Slack and SMTP were tested with capture channels only.
6. **The OS keychain** (`keyring`), and the desktop key flow.
7. **The Tauri desktop shell, the NSIS installer, signing, macOS, Linux**, and the GitHub release workflow.
8. **Hosted mode**: Docker, Compose, Caddy, HTTPS, a real domain.
9. **The scheduler across a real market close**, and `tradeos serve` under a long-running load.
10. **Deflated Sharpe and PBO against published worked examples**, ADF p-values against statsmodels, short costs against a broker's rates.
11. **Intraday walk-forward on a real year of 5-minute bars.**
12. **Any browser except Edge**, any narrow screen, any screen reader.

### What must be done before anyone puts real money near it

Plain language. This is a research and paper-trading tool. It has no code that sends a real order, and that is on purpose.
Do not add one. If, after all of this, you still want to trade real money, do it by hand at a broker, using TradeOS only as one input.

1. **Run it on real data first, with no money.** Fetch real prices for your markets, rerun every backtest, and read the leaderboard. Expect most strategies to lose to buy-and-hold after costs. Treat a "robust" badge as a reason to look closer, not as a promise.
2. **Check the numbers against a second source.** Compare a sample of downloaded prices with another provider. Check Deflated Sharpe and PBO against published examples and the ADF p-values against statsmodels. Until then the statistics are untrusted.
3. **Understand survivorship bias.** The watchlists are today's names. Results on them look better than they would have been.
4. **Run the paper module for weeks, not days**, with real Alpaca paper keys (never live keys: the code refuses them). Compare the fills, the slippage and the tracking error with what the backtest assumed. Confirm that the paper account and TradeOS's records agree every day. Fix every mismatch before you believe anything.
5. **Practise the kill switch** from the app and from the command line, including with the engine frozen. Know where `kill.flag` is.
6. **Test the failure cases on purpose**: unplug the network, restart the engine in the middle of a session, let a bar arrive late. Read what the module does.
7. **Build and sign the installers on each system and run the smoke tests** (`docs/RELEASE_CHECKLIST.md`). An unsigned, never-run installer is not something to trust with keys.
8. **Keep keys safe**: paper keys only, in the OS keychain or the server environment, never in files you share. Rotate any key that was ever pasted into a chat or a log.
9. **Remember the limits of the data and the models.** Free data has gaps and revisions; LLM briefs can be wrong even when grounded; every alert is a prompt to think, not an instruction.
10. **Never put money you cannot afford to lose behind a signal tool**, and none of this is financial advice.

Skipped or not checked: everything under "Not verified" and the list of what never ran on real data. The main risk is the same as in every week: all results are synthetic, and the paper adapter has only met a fake of itself.
