# TradeOS Week 5 build plan: desktop, hosted mode and the rest of the core (spec v2.2, section 12 Week 5, days 21-25)

Same rules as earlier weeks: paper-only, no real keys or paid services, no network except localhost and the pip/npm registries, D1-D13 accepted, spec not edited. Deviations continue at entry 84. Host check (start of week): no Rust (`cargo`, `rustc`), no Docker, no Caddy, no NSIS, no PyInstaller, no macOS or Linux machine. C: 10.5 GB free (stop under 4 GB). Part 1 (traversal check) is committed (`docs/TRAVERSAL_CHECK.md`).

## Spec deliverables and what this host can verify

| Day | Spec deliverable | Built and verified here | Written but not built or run here |
|---|---|---|---|
| 21 | `engine_main.py` and PyInstaller sidecar; Tauri 2 shell: port and token, start-up and shutdown, splash, single instance | `engine_main.py` (`--mode --port --data-dir`, token and keys over stdin, engine lock, `cli.token`, orphan watch on parent pid and stdin); tested as a real subprocess | PyInstaller spec and Tauri project (`src-tauri/`): no Rust, no PyInstaller |
| 22 | Keychain secrets, tray, notifications, start at login, file dialogs; signed updater; NSIS via `release-desktop.yml`; desktop smoke test | Secret store with OS keychain backend (`keyring`, optional) and a tested fallback; the `PUT /secrets` desktop path; the Origin allow-list for desktop mode; a Python desktop smoke test of the sidecar contract (start, health, token, stdin close shuts it down) | Tauri tray, notifications, autostart, dialogs, updater config, `release-desktop.yml`: written, never compiled or run |
| 23 | Hosted mode: login, TOTP, sessions, CSRF, rate limiting; Compose + Caddy; backups and restore; security tests | `/auth/*` (scrypt password hash, RFC 6238 TOTP, sessions, CSRF header, progressive lock-out, owner notification), hosted start refusal without password, backup and restore commands, security tests; local-mode token exchange for a cookie session | `docker-compose.yml` and `Caddyfile`: written, never run (no Docker) |
| 24 | Strategies 14-20; market context into the Macro agent; `ccxt` adapter; XTB import and overlay | Strategies 14-20 with the property tests; context (VIX, VIX3M, breadth, FRED) with offline fixtures; `ccxt` adapter over an injected exchange; `xtb_csv`, `import-xtb`, `/import/xtb`, `/trades`, overlay in Ticker view | Live Yahoo, FRED and ccxt endpoints: never called |
| 25 | Keys and setup: `.env.example`, `setup.ps1` / `setup.sh`, first-run wizard; README draft; `v0.5.0` tag builds installers | `.env.example` check, `setup.ps1` run on this host, wizard (route and screen), README, local tag `v0.5.0` | `setup.sh` (no Linux/macOS), installers and their smoke tests |

## Order of work

1. Day 24 Python first (strategies, context, ccxt, XTB): pure code, fully testable here. Committed per piece.
2. Day 21-22 sidecar, secrets, desktop contract and smoke test; then the Tauri and CI files as source.
3. Day 23 hosted mode and its security tests; Compose and Caddy files.
4. Day 24 and 25 web changes (trade overlay, first-run wizard, login screen), setup scripts, README.
5. Before the last commit of each day: full Python suite, ruff, mypy, tsc, ESLint, Vitest, Playwright (Edge channel). Report in `docs/WEEK5_REPORT.md`.

## Exit criteria (copied from the spec)

- **Desktop:** download the installer, open TradeOS, the demo runs in under 5 minutes, offline.
- **Source:** fresh clone, `scripts/setup.ps1` (pip + npm), `tradeos ui` works in under 10 minutes on Windows.
- **Hosted:** `docker compose up -d`, log in over HTTPS, the demo runs.

Expected verdicts: Desktop **cannot be shown** (no installer can be built: no Rust, no PyInstaller; the sidecar contract is verified instead). Source **can be shown** (timed run of `setup.ps1` plus `tradeos ui` in a fresh clone). Hosted **partly**: login, CSRF, TOTP and lock-out are tested through a real socket; Compose, Caddy and HTTPS are not run.

## What I defer and why

| Item | Why |
|---|---|
| Adding strategies 14-20 to the default profiles | Their warm-ups (258 to 380 bars) and the demo/golden tests are tuned to the current lists; the spec's profile table is wired when styles land (Weeks 6-7). They run through `tradeos backtest --strategies` and the API. |
| RS rank across the watchlist and the RS line vs a benchmark in strategies 19 and 20 | Strategies do not receive a benchmark or universe yet; a stand-in is used and logged (entry 85). |
| macOS and Linux installers, signing, notarization | Need those machines and certificates; CI steps are written, not run. |
| Real-engine-restart reconnect test, axe audit, dockview | Not Week 5 scope. |
