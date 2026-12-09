# Release checklist (spec 12, days 44 and 45)

Status on the build machine (Windows, no MSVC, no Docker, no macOS or Linux, no GitHub remote):
**nothing below the line "Done here" has been done.** `v1.0.0` is not published and no tag exists.

## Done here

- [x] Full Python regression (`pytest tests`), ruff, mypy, tsc, ESLint, Vitest, Playwright (Edge): see `docs/WEEK9_REPORT.md`.
- [x] Paper-trading week on synthetic demo data with zero reconciliation mismatches (`docs/week9_paper_session_output.txt`).
- [x] Windows sidecar: frozen engine starts in 2.3 s median (`deploy/smoke_frozen.py`, `docs/STARTUP_FIX.md`).

## Before a release (each item needs a person or a machine this build did not have)

### 1. Windows installer (`docs/DESKTOP_BUILD_REPORT.md`)
- [ ] Install the MSVC build tools and Rust, then `cargo tauri build` for the NSIS installer.
- [ ] Run the installer on a clean Windows 11 machine and on Windows 10. Check: starts, shows the Signal board on demo data,
      closes without leaving `tradeos-engine.exe` running, a second launch does not start a second engine.
- [ ] Code signing: buy or request an Authenticode certificate; sign `tradeos.exe`, `tradeos-engine.exe` and the installer
      (`signtool sign /fd SHA256 /tr <timestamp-url> /td SHA256 ...`); verify with `signtool verify /pa`. Without it SmartScreen warns.
- [ ] Record the SHA-256 of every artifact (`Get-FileHash -Algorithm SHA256`).

### 2. macOS (day 44)
- [ ] Build on macOS 13 or later, arm64 and x86_64 (`cargo tauri build --target universal-apple-darwin`).
- [ ] Sign with a Developer ID Application certificate (`codesign --deep --options runtime --sign "Developer ID Application: ..."`),
      notarise (`xcrun notarytool submit ... --wait`), staple (`xcrun stapler staple`). Check with `spctl -a -vv`.
- [ ] Smoke test: launch, Signal board loads on demo data, quit leaves no engine process, keychain stores a test key.

### 3. Linux (day 44)
- [ ] Build on Ubuntu 22.04 (AppImage and .deb). Needs `libwebkit2gtk-4.1-dev`, `libsoup-3.0-dev` and the Tauri prerequisites.
- [ ] Smoke test on a clean Ubuntu and a clean Fedora: launch, demo data, quit leaves no engine process, Secret Service keyring works.
- [ ] Sign the checksums file with a GPG key (`gpg --detach-sign --armor SHA256SUMS`).

### 4. Real data and real services (never run in this build)
- [ ] One real download per market (Yahoo daily, Stooq, ccxt, Dukascopy, Alpaca data); compare a sample of bars with a second source.
- [ ] Deflated Sharpe and PBO against published worked examples; ADF p-values against statsmodels.
- [ ] LLM providers: run `tradeos llm eval` against at least one cloud and one local model, with real keys.
- [ ] Alpaca paper account: run the paper module for two weeks with real paper keys and compare fills with the fake server's assumptions
      (`docs/DEVIATIONS.md` 151).
- [ ] The hosted Docker image: build, start behind Caddy with a real domain, log in, check the cookie and CSRF flow.

### 5. Documentation and release
- [ ] README screenshots of all 7 apps from a real-data run (`E2E_SHOTS=1 npx playwright test e2e/screenshots.spec.ts`).
- [ ] Demo video (about 3 minutes: `tradeos demo`, Signal board, Ticker view, Backtest lab, Paper trading, kill switch).
- [ ] Final strategy and model eval reports on real data (`evals/strategies/`, `tradeos llm eval`).
- [ ] CI green on the three operating systems (`.github/workflows/release-desktop.yml` was written, never run).
- [ ] Tag `v1.0.0`, attach the installers, `SHA256SUMS` and its signature, copy the changelog from `docs/WEEK*_REPORT.md`.

## Never skip

The kill switch test from the app and from the CLI on a machine with a real engine running, with the engine hung
(`docs/WEEK9_REPORT.md`, "What must be done before anyone puts real money near it").
