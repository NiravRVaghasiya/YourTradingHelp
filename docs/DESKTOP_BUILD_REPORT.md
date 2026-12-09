# Desktop build report (Week 5 follow-up, spec v2.2 sections 8.5 and 11.6)

Date: 2026-12-08. Host: Windows 11, Python 3.13.2, project venv `.venv`.
Deviations: 96, 97, 98 (`docs/DEVIATIONS.md`).

**Status: desktop row = engine packaged PASS, shell NOT BUILT.**
The PyInstaller sidecar builds, fits the size target, starts well under 8 s and passes the
sidecar contract smoke test on the packaged `.exe`. The Tauri shell (`src-tauri/`) was not
compiled. The host has no MSVC C++ linker, and the owner decided not to install the Visual
Studio Build Tools. No installer, signing or updater exists. The Week 5 desktop exit criterion
("download the installer, open TradeOS, the demo runs in under 5 minutes, offline") therefore
stays **FAIL**.

## What was installed

| What | Version | Where | Size |
|---|---|---|---|
| rustup + stable toolchain, profile `minimal` (user level, no admin, PATH not modified) | rustup-init from static.rust-lang.org; rustc 1.100.1 (2026-11-25), cargo 1.100.1, `stable-x86_64-pc-windows-msvc` | `%USERPROFILE%\.rustup`, `%USERPROFILE%\.cargo` | 597 MB + 554 MB (`.cargo\bin` 171 MB plus `.cargo\registry` 382 MB of downloaded crate sources, a cache that is safe to delete) |
| PyInstaller (into the project venv only) | 6.22.3, with pyinstaller-hooks-contrib 2026.11, altgraph, pefile, pywin32-ctypes, setuptools 84.2.1 | `tradeos\.venv` | small |
| keyring (the project's own `desktop` extra, `pyproject.toml`) | keyring >= 24, backend `WinVaultKeyring` | `tradeos\.venv` | small |

Not installed: the Visual Studio Build Tools (owner decision), Docker, Caddy, NSIS, signing
certificates, the Tauri CLI. To use cargo in a new shell, run `$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"`.

## Prerequisites found

- C: free space before: **10.66 GB** (10,658,750,464 bytes).
- MSVC / `link.exe`: **missing**. `vswhere -all -products *` finds only SQL Server Management Studio 22. There is no `Microsoft Visual Studio\2022\BuildTools`.
- WebView2 runtime: not checked (the registry read was refused by a host policy guard). Windows 11 ships it.
- Tauri CLI: not present (`web/node_modules/@tauri-apps/cli` absent, `cargo tauri` not installed). The CI workflow uses `tauri-apps/tauri-action`.

## What built

### Engine sidecar (PyInstaller): PASS

`pyinstaller deploy/tradeos-engine.spec --noconfirm` produced `dist/tradeos-engine/` (one folder,
1567 files, **205.3 MB**; target under 400 MB). The build is about 3 minutes.

Spec findings:
- `keyring.backends` was "not found" until `keyring` (the `desktop` extra) was installed. Without it the frozen engine has no keychain, and `PUT /secrets` answers 501. The spec comment now says so.
- Remaining build warnings are harmless: `jinja2` (an optional import of a hook), `scipy.special._cdflib` (a hook name absent in this scipy), the optional Linux keyring backends and `win32cred`. keyring falls back to `win32ctypes`, which is bundled.
- `config/` is bundled (`_internal/config/tradeos.yaml`). `web/dist` is not, and does not need to be: in desktop mode the Tauri shell bundles the UI (`frontendDist: ../web/dist`) and the engine serves only the API.

### Tauri shell (Rust): NOT BUILT

- `cargo check` in `src-tauri/` resolved and downloaded all dependencies (tauri 2.13.0, tauri-utils 2.11.0, keyring 3.6.3; `src-tauri/Cargo.lock` is committed). It then failed at the first build script: `error: linker 'link.exe' not found`. `cargo check` cannot run without a linker, because build scripts and proc macros (proc-macro2, serde, quote, thiserror) are host binaries that must be linked before any type checking. **Nothing in `main.rs` was type-checked.**
- Without MSVC, the only route is the `x86_64-pc-windows-gnu` toolchain, which bundles its own MinGW linker. It was not installed, because the owner said not to install a linker.
- `cargo tauri build`, the app launch, the UI check and the screenshot were not attempted.

## What ran

### Packaged sidecar smoke test (`deploy/smoke_frozen.py`, same contract as `tests/integration/test_desktop_smoke.py`)

Each run: start `tradeos-engine.exe --mode desktop --port P --data-dir D --no-scheduler`, send `{"token", "keys"}` as one JSON line on stdin (never argv), poll `/health`, then check `/api/v1/status` without a token, with a wrong token and with the right token, plus CORS for `Origin: http://tauri.localhost`. Then close stdin, wait for exit and reopen the DuckDB store to prove the lock is free.

| Check | Result |
|---|---|
| Runs after the fix in D96 | **40 of 40 PASS** (30 + 10 on the final build) |
| Start to `/health` (target 8 s) | 2.11 to 4.42 s, mean 2.8 s; first run after a fresh build 2.70 s (warm disk cache; a cold first start after install was not measured) |
| `/api/v1/status` without a token / wrong token | 401 / 401 |
| With the token | 200 |
| `Origin: http://tauri.localhost` on `/health` | 200 (allowed) |
| Exit after stdin closes | exit code 0, 0.2 to 5.4 s; lock free afterwards |

**Bug found and fixed (D96):** before the fix, 4 of 30 frozen runs (and 3 of about 43 source runs) never exited. A stack dump showed `should_exit` set and the event loop idle. On Windows, CPython 3.13.2 skips `Server._detach` when `sock.shutdown()` raises `ConnectionResetError`, so `Server.wait_closed()` never returns, and uvicorn 0.55 waits for it with no limit. `engine_main` now sets `timeout_graceful_shutdown=5`. The Tauri shell would have killed the engine after 15 s anyway, but without a clean DuckDB checkpoint.

### Keychain names (D97)

Checked against the real Windows Credential Manager and the keyring 3.6.3 crate source (`src/windows.rs:378`, `format!("{user}.{service}")`):

- Before: Python wrote target `TradeOS` for the first key and `FRED_API_KEY@TradeOS` for later ones. The Rust shell reads `FRED_API_KEY.TradeOS`, so it would never have seen a key saved in Settings.
- Now: on Windows the Python service is `<NAME>.TradeOS` (`secrets_store.service_for`). The packaged engine's `PUT /api/v1/secrets/FRED_API_KEY` (dummy value) created target `FRED_API_KEY.TradeOS`, which was deleted afterwards. No real TradeOS entry existed before or remains after.
- New tests: `tests/unit/test_secrets_store.py` covers the naming per platform and a real Credential Manager round trip on Windows under a probe service.

### WebView origins (D92 open point)

Confirmed from the tauri 2.13.0 source docs (`src/app.rs`, `register_uri_scheme_protocol`): on Windows the origin is `http://tauri.localhost` (`https://` with `useHttpsScheme`); on macOS and Linux it is `tauri://localhost`. These match the D92 defaults. This was read from source, not observed in a running WebView.

### Checks before commit

- `pytest` (full suite): **726 passed**, no failures or skips (724 in Week 5, plus 2 new). The changed areas were re-run after the last edits: `test_secrets_store.py`, `test_desktop_smoke.py`, `test_api_settings.py`, 22 passed.
- `ruff check .`: clean. `ruff format --check`: 210 files formatted. `mypy src` plus the new files: no issues in 154 files.
- `tsc --noEmit`, ESLint: clean. Vitest: 26 passed. Playwright: 9 passed, 2 skipped (screenshot tests, as in Week 5).

## Desktop row of the Week 5 exit criteria

| Part | Result | Evidence |
|---|---|---|
| Engine packaged (PyInstaller, size, start time, sidecar contract, clean exit) | **PASS** | 205.3 MB < 400 MB; `/health` max 4.42 s < 8 s; 40 of 40 smoke runs |
| Keychain names shared with the shell (Windows) | **PASS on the Python side**, Rust side read from crate source only | D97 |
| WebView origins | **Confirmed from Tauri source**, not observed | D92, D98 |
| Tauri shell compiled and launched, UI served, clean exit, screenshot | **NOT BUILT** | no MSVC linker (owner decision) |
| Installer, demo under 5 minutes offline | **FAIL (not built)** | no shell, no NSIS |

## Still not verified

- Any Rust compile of `src-tauri/`: `main.rs`, the plugin APIs, tray, single instance, splash, close handling.
- The installer (NSIS, dmg, AppImage, deb), signing (Authenticode, Apple), the updater key (`tauri.conf.json` still has a placeholder pubkey), autostart.
- macOS and Linux: the sidecar build, the keychain (Keychain, Secret Service) and the WebView origin in practice.
- Cold first start after install. The 8 s figure above uses a warm disk cache.
- The web app reading `port` from the URL fragment (D93, still open), which the shell needs.
- WebView2 presence (not read; expected on Windows 11).

## What a CI runner or another machine must run to build the shell

On Windows (as `windows-latest` in `.github/workflows/release-desktop.yml`, which has never run):

1. Prerequisites: Visual Studio 2022 Build Tools with the C++ workload (`winget install Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"`, about 3-4 GB download and 6-8 GB on disk), the WebView2 runtime, Rust stable MSVC, Node 22, Python 3.12+, and the Tauri CLI (`cargo install tauri-cli --version "^2" --locked`, or `tauri-apps/tauri-action`).
2. Fix what the first build will need, found while reading the shell against Tauri 2.13 (not compiler-checked):
   - `src-tauri/icons/` is missing. On Windows, tauri-build needs `icons/icon.ico`; generate the set with `cargo tauri icon <1024px.png>`.
   - `WebviewUrl::App("splash.html")` resolves from `frontendDist` (`web/dist`), but `splash.html` sits in `src-tauri/`. Move it to `web/public/`.
   - `build.rs` was missing; it was added in this change (`tauri_build::build()`).
   - Expect API fixes in `main.rs` (written without a compiler).
3. Build:
   ```
   cd web; npm ci; npm run build; cd ..
   python -m pip install -e ".[desktop]"
   pyinstaller deploy/tradeos-engine.spec --noconfirm
   python deploy/smoke_frozen.py
   New-Item -ItemType Directory -Force src-tauri/binaries | Out-Null
   Copy-Item -Recurse dist/tradeos-engine src-tauri/binaries/tradeos-engine
   cd src-tauri; cargo tauri build --bundles nsis     # or --no-bundle for the .exe only
   ```
4. Launch `src-tauri/target/release/tradeos-desktop.exe` and check: the splash appears, then the main window; Task Manager shows `tradeos-engine.exe` as a child; `%APPDATA%\dev.tradeos.desktop\engine.lock` exists; Quit from the tray ends both processes within 15 s.
5. For a release, also: `tauri signer generate` and put the public key in `tauri.conf.json`, plus the signing secrets the workflow lists.

## Disk use

| | Free on C: |
|---|---|
| Before | 10.66 GB (10,658,750,464 bytes) |
| After | 9.20 GB (9,203,757,056 bytes) |

What remains: the Rust toolchain (`.rustup` 597 MB, `.cargo\bin` 171 MB; kept, as approved), the cargo crate cache (`.cargo\registry` 382 MB; safe to delete, re-downloaded by the next build) and `dist/tradeos-engine` (205 MB, git-ignored; the packaged sidecar, kept for a hand test). Deleted: `build/` (72 MB of PyInstaller work files), `src-tauri/target` (2 MB, the failed `cargo check`), the rustup-init download and the build logs. No cargo build output of any size was produced.

Skipped or not checked: Rust compile, installer, signing, macOS and Linux, cold start, WebView2 presence.
