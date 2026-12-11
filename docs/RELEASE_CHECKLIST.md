# Release checklist (spec 12, days 44 and 45)

Status: the Windows portable app is built and smoke-tested locally. `v1.0.0` is not published and no tag exists.

## Done here

- [x] Full Python regression (`pytest tests`), ruff, mypy, tsc, Vitest.
- [x] Windows portable app: `python deploy/build_portable.py` builds `dist/YourTradingHelp-<version>-windows-x64.zip`;
      the engine smoke test (`deploy/smoke_frozen.py`) passes, the window opens, the engine stops when the window closes.

## Before a release (each item needs a person or a machine this build did not have)

### 1. Windows
- [ ] Run the portable app on a clean Windows 11 machine and on Windows 10. Check: starts, shows the Signal board,
      closes without leaving `yourtradinghelp-engine.exe` running, a second launch does not start a second engine.
- [ ] Code signing: buy or request an Authenticode certificate; sign `YourTradingHelp.exe` and `yourtradinghelp-engine.exe`
      (`signtool sign /fd SHA256 /tr <timestamp-url> /td SHA256 ...`); verify with `signtool verify /pa`. Without it SmartScreen warns.
- [ ] Record the SHA-256 of every artifact (`Get-FileHash -Algorithm SHA256`).
- [ ] Tag `v1.0.0` and run `.github/workflows/release-desktop.yml` (written, never run on GitHub); attach the zip and `SHA256SUMS`.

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
- [ ] LLM providers: run `yth llm eval` against at least one cloud and one local model, with real keys.
- [ ] Alpaca paper account: run the paper module for two weeks with real paper keys and compare fills with the fake server's assumptions
      (`docs/DEVIATIONS.md` 151).
- [ ] The hosted Docker image: build, start behind Caddy with a real domain, log in, check the cookie and CSRF flow.

### 5. Documentation and release
- [ ] README screenshots of all 7 apps from a real-data run (`E2E_SHOTS=1 npx playwright test e2e/screenshots.spec.ts`).
- [ ] Demo video (about 3 minutes: `yth demo`, Signal board, Ticker view, Backtest lab, Paper trading, kill switch).
- [ ] Final strategy and model eval reports on real data (`yth llm eval`).

## Never skip

The kill switch test from the app and from the CLI on a machine with a real engine running, with the engine hung
(README, "Before real money").
