# Week 5 report: desktop, hosted mode and the rest of the core (spec v2.2, section 12 Week 5)

Status: **Source exit criterion PASS. Desktop exit criterion FAIL (no installer exists). Hosted exit criterion FAIL as stated (Compose, HTTPS and the demo over HTTPS were never run); its login, CSRF, TOTP and lock-out parts pass on a test client.** Plan: `docs/BUILD_PLAN_W5.md`. Deviations 84-95. Local git on `main`, tag `v0.5.0` (local only, no remote, nothing builds from it).

Part 1 (traversal) is separate: `docs/TRAVERSAL_CHECK.md`, commit `7a9c4ee`. 46 raw probes on a real socket all returned `index.html`; no file outside `web/dist` was served; no code change; 23 regression tests added.

Checks at the end (all after the last code change):
- `pytest tests`: **724 passed** (723 in the full 700 s run, plus the schema-sync test re-run after regenerating `openapi.json` for version 0.5.0).
- `ruff check`, `ruff format --check` (224 files), `mypy src` (152 files): clean.
- `tsc --noEmit`, `eslint .`: clean. `vitest run`: 26 passed (2 new). `playwright test` (Edge channel): 9 passed, 2 screenshot tests skipped as before.
- `vite build` OK. C: 10.0 GB free. No engine process left running.

## Exit criteria

| Criterion | Result | Evidence |
|---|---|---|
| **Desktop:** download the installer, open TradeOS, the demo runs in under 5 minutes, offline | **FAIL (not built)** | No Rust toolchain, no PyInstaller, no NSIS, no macOS or Linux host, repo has no remote. What exists and was verified: the sidecar `engine_main.py` as a real subprocess (`tests/integration/test_desktop_smoke.py`, 4 tests: token and key over stdin, `/health`, 401 without a token, `cli.token` and `engine.lock` written, `/status` says `desktop`, clean exit on stdin close and on parent exit, lock released, bad handshake exits 2). What is only written: `src-tauri/` (never compiled), `deploy/tradeos-engine.spec`, `release-desktop.yml` (never run). |
| **Source:** fresh clone, `scripts/setup.ps1` (pip + npm), `tradeos ui` works in under 10 minutes on Windows | **PASS** | `git clone` of the repo to a scratch folder, `powershell -File scripts\setup.ps1`: exit 0 in **293 s** (pip and npm caches were warm, so a cold machine is slower and the 10-minute bound is not shown for it), including the offline demo. Then `tradeos ui --no-open`: `/health` ok, `/` returned the 390-byte app page, `/api/v1/status` without a token 401. Stopped afterwards; the clone was deleted. |
| **Hosted:** `docker compose up -d`, log in over HTTPS, the demo runs | **FAIL as stated; parts PASS** | No Docker, no Caddy, no domain: Compose, Caddyfile, Dockerfile, HTTPS and the demo through them were never run. Passing on a `TestClient` (`tests/integration/test_auth.py`, 13 tests): refusal to start without a password or an `https://` domain, login with cookie flags (HttpOnly, Secure, SameSite=Strict), CSRF required on writes, bearer refused, TOTP required when set (RFC 6238 vector), progressive delay and growing lock-out with an owner notice, WebSocket Origin and Host checks, secrets not writable. The web app has no login screen (entry 90), so a person cannot log in through the app. |

## Deliverables by day

| Day | Built and verified | Written, not built or not run |
|---|---|---|
| 21 | `engine_main.py` (handshake, orphan watch, config seeding, `--mode`), `tradeos-engine` script, smoke test on a real process. Found and fixed: Windows access violation at exit (entry 91), `/status` reporting the config's mode instead of the run mode. | PyInstaller spec; Tauri shell (port, token, sidecar start, splash, single instance, close). |
| 22 | `secrets_store.py` (keychain interface, in-memory store tested, `PUT /secrets` in desktop mode writes it), desktop origin list (unverified defaults), sidecar smoke test. | Tray, notifications, autostart, dialogs, signed updater config, NSIS via `release-desktop.yml`. Tray "Run scan now" and "Pause scans" do nothing yet. The real `keyring` backend was never run. |
| 23 | `api/auth.py`, scrypt, TOTP, sessions, CSRF, lock-out, local token exchange, `set-password`, `backup`, `restore` (tested, 2 tests), 13 security tests. | `docker-compose.yml`, `Caddyfile`, `Dockerfile`. |
| 24 | Strategies 14-20 (7, all property tests), market context (VIX, VIX3M, FRED parser, breadth) in the Macro agent and template, `ccxt` adapter, XTB import (`import-xtb`, `/import/xtb`, `/trades`), `/context`, `fetch-context`, trade markers in the Ticker view (Vitest). | Live Yahoo, FRED, ccxt and a real XTB export were never used. The trade overlay is not in a Playwright test. |
| 25 | `setup.ps1` run on a fresh clone, `.env.example` unchanged (already lists the keys), README draft, local tag `v0.5.0`. | `setup.sh` not run; **first-run wizard not built**; no installers from the tag. |

## Spec review of the diff

- Section 8.4 auth table: local-mode cookie exchange and CSRF exist in the API but the app does not use them (entry 90). Hosted login exists in the API only.
- Section 8.6: argon2 replaced by scrypt (89); `torch` and weights not in the image (93); S3 backup not built (94).
- Section 6.3: strategies 19 and 20 use stand-ins for relative strength (85); strategies 14-20 are not in the default profiles (84).
- Section 8.1: `POST /import/xtb` takes a CSV body, not multipart (88).
- The spec was not edited.

## Not verified

- Everything under "Written, not built or not run" above. The Rust code may not compile.
- Desktop WebView origins (`tauri://localhost`, `http://tauri.localhost`) and the keychain target names shared by the Rust `keyring` crate and the Python package.
- The 8-second sidecar start target on an installed build; the PyInstaller size target (400 MB).
- Real Yahoo (`^VIX`, `^VIX3M`), FRED, ccxt and XTB formats; breadth on a broad universe.
- The cookie path in a browser; CSRF header use by the app.
- TOTP code reuse inside its window is not blocked; sessions are in memory.
- The 10-minute source install on a machine with cold caches or without Node.js preinstalled.
- Behaviour behind a real reverse proxy (`trust_proxy` and `X-Forwarded-For`).

## Open items from Week 4B that were not touched

Typed Pydantic response models (entry 78), signal-history route for chart markers, robustness, portfolio and regime routes, `/portfolio/plan`, scorecard route, real-engine-restart reconnect test, axe audit, `dockview`.

## What Week 6 needs first

1. A machine or CI with Rust, Docker, PyInstaller (and ideally macOS and Linux) to compile and run what is written: `cargo tauri build`, `pyinstaller deploy/tradeos-engine.spec`, `docker compose up`, then confirm the Tauri origins and the keychain names. Until then the Desktop and Hosted criteria stay FAIL. Install of any of these toolchains needs the owner's go-ahead.
2. Web app: read `port` and token from the shell's fragment, a login screen for hosted mode, switch to the cookie session with the CSRF header, the first-run wizard.
3. Pass a benchmark and the universe into strategies so 19 and 20 can use real relative strength, and add strategies 14-20 to the profiles with the style and market packs (Weeks 6-7).
4. Try `fetch-context`, `import-xtb` and ccxt against the real sources with the owner's own keys and a real XTB export.
5. Scan and Pause actions behind the tray menu, daily backup scheduling in the engine, TOTP replay protection.

Skipped or not checked: see "Not verified". Main risk: the unbuilt desktop and hosted parts can fail on first real use.
