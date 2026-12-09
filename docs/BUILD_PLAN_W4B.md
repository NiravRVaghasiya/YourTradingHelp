# TradeOS Week 4B build plan: the web app (spec v2.2, section 12 Week 4, days 16-20)

Continues `BUILD_PLAN_W4.md` and `WEEK4_REPORT.md` now that Node.js LTS with npm is installed (`C:\Program Files\nodejs`, node 26, npm 11). Same rules: paper-only, no real keys or paid services, no network except localhost and the npm registry, D1-D13 as accepted, spec not edited. Deviations continue at entry 77.

## Order of work

1. **Toolchain.** `npm install` of a lean stack, local to `web/` only (`node_modules/` and `dist/` ignored by git). `openapi-typescript` replaces `scripts/gen_api_types.py`; `client.ts` is rewritten over its `paths` table; `tsc`, ESLint and Vitest run on the code that exists; `src/main.tsx` is added. `npm cache clean --force` at the end.
2. **Screens, in the spec's order**, each built against the engine on 127.0.0.1 with `tradeos demo` data and the built-in demo LLM provider (a sandbox made by `scripts/make_e2e_env.py`: copy of `config/`, synthetic data, no providers):
   1. Shell and **Signal board** (sidebar of apps, top bar with profile selector, symbol search, run-scan, live job progress and connection status, footer, Ctrl+K palette, dark and light themes, token from the URL fragment, WebSocket client wired to the stores and to query invalidation).
   2. **Ticker view** (Lightweight Charts candles and volume, signal markers, RSI and MACD panes, indicator picker with pack and repaint badges, timeframe switcher and keys 1-9, vote table, regime readout).
   3. **Backtest lab** (run as a job with live progress, equity vs buy-and-hold, drawdown, metrics, trades, compare up to 4 runs, OOS-consumed banner) and **Leaderboard** (ranked rows with Sharpe whiskers, insufficient-evidence flag, multiple-testing line, redundancy heatmap).
   4. **Agents** (brief, specialist tabs, live agent trace, budget meters) and **Settings** (watchlist and profiles, costs, Providers, Routing, model leaderboard, alert channels, key status and key set).
3. **Playwright suite of spec 11.6** against `tradeos ui` serving `web/dist` on demo data, driven through the installed Microsoft Edge (`channel: "msedge"`), so no browser download. Flows: open Signal board then a row in Ticker view; add an indicator pane; run a backtest and see live progress; open a brief with the agent trace; change a setting and see it persist; kill the WebSocket and check it reconnects. It runs only if free space on C: stays above 4 GB (checked at start: 10.3 GB).
4. **Unit tests (Vitest):** stores, formatters, chart-data adapters, and the WebSocket reconnect logic (the existing Node tests move under Vitest).
5. **Real run:** `npm run build`, then `tradeos ui` started as a background process on a real localhost port; check `/health`, the app page and the fragment-token flow; keyboard access and both themes checked on the main screens; screenshots saved under `docs/`.
6. Before the last commit: full Python suite, ruff, mypy, `tsc`, ESLint, Vitest. Report in `docs/WEEK4B_REPORT.md`.

## Stack (installed locally, lean)

React 18, Vite 5, TypeScript 5, TanStack Query 5, Zustand 4, Lightweight Charts 4, Apache ECharts 5 (tree-shaken imports only), `cmdk`, Vitest 2, ESLint 9 with typescript-eslint, `@playwright/test`, `openapi-typescript` 7.

## What I defer (and why)

| Item | Why | Lands |
|---|---|---|
| Tailwind CSS, Radix UI, TanStack Table, `dockview` | Plain CSS variables and native elements give the keyboard, theme and contrast behaviour needed with 5 fewer packages; dockview adds a large layout dependency whose value (dockable layouts saved per profile) is not in the exit criteria | Week 5 or later |
| Historic signal markers on the chart, per-strategy markers over time | The API returns the latest signal only (`/signals/{symbol}?date=`); the chart marks the latest bar and the trades of the selected backtest | When a signal-history route exists |
| Sessions shading, intraday levels, higher-timeframe overlays, Chronos band, XTB trade overlay, anchored VWAP and volume profile overlays | Need intraday data, `htf.py`, Chronos, `/trades` (entry 76) | Weeks 5-7 |
| Portfolio plan panel, robustness, portfolio and regime tabs of the Backtest lab, pairs, Deflated Sharpe, PBO, trust badge, indicator scorecard rows | Routes do not exist yet (entry 76); the screens show a labelled placeholder, not invented numbers | Weeks 5-8 |
| Paper trading app | Spec: "shown when enabled"; the paper layer is Week 9 | Week 9 |
| Cookie session and CSRF value from the token exchange | `/auth/*` is not built; the app keeps the fragment token in `sessionStorage`, strips it from the address bar, and sends it as a bearer header | Week 5 (hosted mode) |
| Drag-and-drop routing chains | Chains are edited with move up/down buttons (keyboard accessible); drag and drop later | Later |
| Desktop smoke test, hosted security checks | Desktop shell and hosted mode are Week 5 | Week 5 |

## Exit criteria (spec section 12, Week 4)

> `tradeos ui` opens the app at 127.0.0.1:8000. On demo data every app works, live progress and signals arrive over WebSocket, and the end-to-end suite passes.

"Every app" means the apps that exist at this stage: the paper-trading app is not built (Week 9) and is judged as such in the report.
