# TradeOS Week 4 build plan (spec v2.2, section 12: The web app)

Same rules as Weeks 1-3: paper-only, no real keys, no network except localhost, D1-D13 as accepted, light dependencies.

## Host finding that shapes this week

`node` v22.22.2 exists, but only as the private runtime of Kiro-Cli (`...\Local\Kiro-Cli\node.exe`). There is **no `npm` or `npx`** on the machine (`where.exe npm` finds nothing; `Program Files\nodejs` does not exist). Without npm nothing from the registry can be installed: no Vite, React, TypeScript, Vitest, Playwright, `openapi-typescript`, Lightweight Charts, ECharts or dockview. I will not install a system runtime or borrow the `bun.exe` that ships with Kiro-Cli (a different tool from the one the spec chose, and its behaviour with Vite, Vitest and Playwright is untested).

So this week builds everything the app stands on that can be built and **verified** with Python and the bare Node runtime, and writes the front-end source files that need no package to be written. What cannot be built or run is listed in the report with the exact need.

## Exit criteria (copied from spec section 12, Week 4)

> `tradeos ui` opens the app at 127.0.0.1:8000. On demo data every app works, live progress and signals arrive over WebSocket, and the end-to-end suite passes.

Expected result: **FAIL** for "every app works" and "the end-to-end suite passes" (no npm); the engine side of `tradeos ui` is built and tested.

## Day by day

| Day | Spec deliverable | What I build |
|---|---|---|
| 16 | Vite + React app, generated API client, shell, WebSocket client with reconnect | Hand-off item 1: `POST /explain` answers the `JobRef` model, `web/openapi.json` regenerated. A stand-in type generator (`scripts/gen_api_types.py`, Python) writes `web/src/api/types.gen.ts` from `openapi.json`, with a drift test (spec 11.6 contract test) until `openapi-typescript` can run. Typed fetch client and WebSocket client with backoff reconnect (`web/src/api/`, `web/src/ws/`) written as erasable TypeScript, unit-tested with `node --test --experimental-strip-types` (reconnect logic only). `package.json`, `vite.config.ts`, `tsconfig.json`, `index.html` written but never installed or built. |
| 17-18 | Signal board, Ticker view, Backtest lab, Leaderboard | Only the API those screens call. Already built in Weeks 1-2: `/signals`, `/bars`, `/indicators`, `/backtest`, `/leaderboard`. Missing and out of this week: `/indicators/scorecard` (scorecard, Week 5 per Week 2 report), `/trades` (XTB import), `/portfolio/plan` (Week 8). The screens themselves are **not built** (no npm). |
| 19 | Agents app and Settings | Hand-off items 2 and 3: `PUT /settings`, `PUT /secrets/{name}`, `GET/POST/DELETE /llm/providers`, `PUT /llm/routing`, `POST /llm/eval`, `GET /llm/eval`, `GET /llm/eval/{run_id}` (model leaderboard); `/llm/usage` gains today's briefs and caps for the budget meters; `brief.agent` payload and trace checked against what the Agents app needs. `.env` loading at engine start (so a saved key persists). |
| 20 | `tradeos ui`, Playwright, accessibility, themes | `tradeos ui` starts the engine, serves `web/dist` from the engine in local and desktop mode (a clear "app not built" page when `web/dist` is missing), opens the browser with the token in the URL fragment. Playwright, the accessibility pass and theme checks are **not done** (no npm). |

Each day: targeted tests after each change; ruff, mypy and the full suite before the day's last commit (frontend lint, type check and tests cannot run; only the `node --test` unit tests do).

## Deferred (and why)

| Item | Why | Lands |
|---|---|---|
| React screens, dockview shell, command palette, themes, charts | Need npm packages | First week npm exists |
| Playwright suite, accessibility and theme pass | Need npm and a browser driver | Same |
| `openapi-typescript` generated types | Need npm; the Python stand-in covers the contract test meanwhile | Same |
| `/indicators/scorecard`, `/trades`, `/portfolio/plan`, `/pairs`, paper routes | Their layers are Weeks 5-9 | Later |
| Desktop-mode secret write (keychain via the shell) | Desktop shell is Week 5; the route answers 501 in desktop mode, 405 in hosted mode | Week 5 |
| Real-model eval in `POST /llm/eval` | `run_matrix` drives a fake transport for every model name (Week 3); recorded in the report | Week 5+ |
