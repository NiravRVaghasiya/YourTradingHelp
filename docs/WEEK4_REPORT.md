# Week 4 report (spec v2.2, section 12: The web app)

Status: **Week 4 is only partly built. The web app itself (screens, charts, Playwright suite) was not built because this host has no `npm`.** The engine side is built and tested: the Settings write routes, the Agents-app events and budget fields, the model leaderboard, `tradeos ui` with static serving, and a typed API client plus WebSocket reconnect client with unit tests. 626 tests pass (`pytest tests -o addopts=""`: `626 passed in 709 s`); `ruff check`, `ruff format` and `mypy src` (136 files) are clean. 8 further unit tests of the TypeScript clients pass under bare Node. Work is in `tradeos/` on `main` (commit `3077a34`), local git, nothing pushed. No new Python dependency. Plan: `docs/BUILD_PLAN_W4.md`. Deviations: `docs/DEVIATIONS.md` entries 69-76.

## The blocker

`node` v22.22.2 exists only as the private runtime of Kiro-Cli (`C:\Users\nrvhari\AppData\Local\Kiro-Cli\node.exe`). `npm` and `npx` are not on the machine (`where.exe npm` finds nothing, `Program Files\nodejs` is absent). Nothing can be installed from the registry, so Vite, React, TypeScript, Vitest, Playwright, `openapi-typescript`, Lightweight Charts, ECharts and dockview were not available. I did not install a system runtime and did not use the `bun.exe` that ships with Kiro-Cli.

**Exact need to unblock:** a Node.js install that includes `npm` (for example the LTS 22 installer from nodejs.org, about 150 MB; C: had 12.3 GB free), then in `web/`: `npm install`, `npm cache clean --force`. After that the screens, the Playwright suite and the real type generator can be built (Week 5 should start there).

## What was built

| Day | Deliverable | Where |
|---|---|---|
| 16 | `POST /explain` answers the `JobRef` model (hand-off 1); `web/openapi.json` regenerated; type generator stand-in and a drift test; typed REST client; WebSocket client with jittered exponential backoff, resubscribe and a refetch hook; `package.json`, `tsconfig.json`, `vite.config.ts`, `index.html` (never installed) | `api/models.py`, `scripts/gen_api_types.py`, `web/src/api/{client,types.gen}.ts`, `web/src/ws/socket.ts`, `web/tests/unit/socket.test.ts` |
| 17-18 | Nothing new in the UI. The routes these screens call that exist already: `/signals`, `/signals/{symbol}`, `/bars`, `/indicators`, `/backtest`, `/leaderboard`, `/regime`. Missing because their layers are later: `/indicators/scorecard`, `/trades`, `/portfolio/plan` (entry 76) | |
| 19 | Hand-off 2 and 3: `PUT /settings`, `PUT /secrets/{name}`, `POST/DELETE /llm/providers`, `PUT /llm/routing`, `POST /llm/eval`, `GET /llm/eval`, `GET /llm/eval/{run_id}`; `brief.agent` events now carry `model`, `fallback_from`, `cost`; `/llm/usage` carries `briefs_today` and the caps; `.env` loaded at engine start | `api/routes_settings.py`, `api/config_io.py`, `agents/graph.py`, `api/routes_agents.py` |
| 20 | `tradeos ui`: serves `web/dist` from the engine with SPA fallback, answers a readable 503 page when it is not built, prints and opens `/#token=...` | `api/static.py`, `cli.py` |

Write-route rules tested: name allowlist (400 otherwise), value one line of 1 to 512 characters with no control characters (400), hosted mode 405, desktop mode 501, the value never appears in any response, in `tradeos.yaml` or in `GET /settings`, `/llm/providers`, `/llm/routing`, `/secrets/status`; an invalid settings patch (empty watchlist, negative fee, a literal secret) returns 422 and leaves the file byte-identical; a provider in use by a routing alias cannot be removed (409); `demo` cannot be removed; a custom endpoint without `base_url` is refused.

## Exit criteria

| Criterion (spec section 12, Week 4) | Result | Evidence |
|---|---|---|
| `tradeos ui` opens the app at 127.0.0.1:8000 | **FAIL** (engine half only) | The command starts the engine and would open the browser, but there is no built app to open. With no `web/dist` the engine serves a 503 page saying so. `test_engine_serves_the_built_app_or_says_it_is_missing` covers the missing page, `index.html` serving, the client-side route fallback, an asset, path traversal refused (`/../` and `%2e%2e`), and `/health`, auth and 404 on the API still winning. Run through `TestClient`, not a real socket, and the command was not started because the shell tool refused a server start. |
| On demo data every app works | **FAIL** | No app exists. |
| Live progress and signals arrive over WebSocket | **PASS for the engine, FAIL for the app** | Engine events and job progress over `/ws` are tested since Week 2 and Week 3 (`brief.agent`, `brief.done`, `alert.sent`). The client's reconnect logic is tested (8 Node tests); no browser ran it. |
| The end-to-end suite passes | **FAIL** | No Playwright suite (needs npm). |
| Spec 11.6 contract test (types regenerate without a diff) | **PASS with a stand-in** | `tests/unit/test_api_types.py`; the committed `types.gen.ts` is produced by `scripts/gen_api_types.py`, not `openapi-typescript` (entry 70). |

## Deviations that matter most

Front end not built (69); stand-in type generator, whose output the real tool will change (70); `PUT /settings` rewrites YAML without comments and keeps a `.bak`, and does not reload profiles or the scheduler (71); desktop secrets answer 501, `.env` is now loaded at startup (72); `POST /llm/eval` for a real `provider/model` still runs against the fake transport, so only `fake` results mean anything (73); job kind `eval` with a rebuild of the `jobs` CHECK on old stores (74); `tradeos ui` untested on a real socket (75).

## Not verified

- No TypeScript was type-checked or linted (no `tsc`, no ESLint); only the client and socket files ran, under Node's type stripping, and `types.gen.ts` was never compiled. The `Req<K>` conditional types in `client.ts` may need adjustment under `tsc`.
- `package.json` versions were never resolved; `index.html` points at a `src/main.tsx` that does not exist.
- `tradeos ui` and the token-in-fragment flow were not run against a real port or browser. Keyboard, accessibility and the dark and light themes were not checked (no UI).
- `.env` writing was tested on a temporary directory only; file permissions (`chmod 600`) have no effect on Windows.
- The model leaderboard shows real rows, but entry 73 applies: evals do not call real models.
- Concurrent `PUT /settings` calls are not serialised; a second writer could overwrite the first's merge.

## What Week 5 needs first

1. A Node install with npm (see "The blocker"), then `npm install` in `web/`, replace `gen_api_types.py` with `openapi-typescript`, adapt `client.ts` to its output, and run `tsc`, ESLint and Vitest on what exists.
2. Build the shell and the Week 4 screens in the order of the spec: shell and Signal board, Ticker view, Backtest lab and Leaderboard, Agents and Settings, then the Playwright flows of spec 11.6 against `tradeos demo` data with `tradeos ui` serving `web/dist`. Add `src/main.tsx`.
3. The routes in entry 76 that those screens still need: scorecard and redundancy (Week 5 scorecard), `GET /trades` with the XTB import.
4. Desktop shell and keychain secret write (entry 72); then the Week 5 items of the spec.
5. From earlier weeks, still open: a real-transport mode for `llm eval` and recorded real adapter fixtures (Week 3 items 4), CLI delegation through `cli.token`, `1w`/`1M` and `htf.py`, the HMM, the statistics module.
