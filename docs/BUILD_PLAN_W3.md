# TradeOS Week 3 build plan (spec v2.2, section 12: Agents, risk and alerts)

Same rules as Weeks 1-2: paper-only, no live trading path, no network or real keys in tests or the demo, light dependencies, D1-D13 as accepted. Real provider adapters are written but only tested against a fake transport. No new third-party runtime dependency (HTTP and SMTP use the standard library; `boto3` is imported lazily and only by the Bedrock adapter).

## Exit criteria (copied from spec section 12, Week 3)

> A daily scan sends an alert with a grounded brief from 8 agents (all except the market specialists), within budget. The Macro and Auditor sections carry the limited inputs described for day 14. Brief eval targets are met on at least one cloud routing preset and one local model, with fallback across providers tested.

"Limited inputs" (day 14): Macro shows the regime label and its inputs, the VIX, yield-curve, credit and breadth fields stay empty until day 24. The Auditor checks trade count, the multiple-testing line and 2x costs; Deflated Sharpe, PBO and parameter stability read `not computed` until day 36.

## Day by day

| Day | Spec deliverable | What I build |
|---|---|---|
| 11 | Risk sizing, position plans in the ensemble | `risk/sizing.py` (`PositionPlan`: ATR14 stop and target, 1% risk, 20% cap, HIGH_VOL halving, confidence < 0.3 gives `None`, short mirror), pro-rata scaling to 100% gross across the watchlist, wired into `run_scan` and stored in `ensemble_signals.sizing`. Alert rule (action change or confidence crossing 0.6 upward, silent baseline) as a pure function used by the scan. |
| 12 | Model-agnostic LLM layer | `agents/llm/`: five protocol adapters (`openai`, `anthropic`, `gemini`, `bedrock`, `azure`) over an injectable transport, `demo` provider, preset catalog (`config/llm_providers.yaml`), model discovery, capabilities, aliases with fallback chains, structured-output cascade with one repair call, token-bucket rate limiter, circuit breaker, caps, usage log, `local_only`, `allowed_providers`; contract tests with recorded-shape fixtures for success, 429, 5xx, timeout, malformed JSON, refusal. |
| 13 | LangGraph graph, context slices, Orchestrator rules; Analyst, Risk, Critic, Brief; grounding guard | `agents/graph.py` (fan-out/fan-in, one revise loop, template fallback, `missing_agents`), `router.py` (rules), `context.py` (slices), `grounding.py` (numbers within tolerance, evidence IDs, hard rules), nodes for the 8 agents (day 14's three included), prompts as versioned files. |
| 14 | News adapters, dedupe, FinBERT; News, Macro, Auditor agents | `data/news/` (RSS, GDELT, Finnhub parsers over an injected fetcher; deterministic synthetic source for the demo; dedupe), `data/sentiment/` (scorer interface, lexicon scorer default, FinBERT loader behind an optional import), `news_items` and `sentiment_daily` in the store, the three agents with their limited inputs; Auditor checks are computed in code from stored runs first. |
| 15 | Alerts dispatcher, dedupe, scheduler; evals; trace endpoint and `brief.agent` events | `alerts/` (Telegram, Slack, email over injected senders, `alerts_log` dedupe, spec 6.7 format plus the brief headline), `scheduler.py`, scan pipeline `pipeline.py` (scan, brief for the top symbols within caps, alerts), `evals/` (whole-brief and per-agent suites, 4-vs-8 agent ablation hook), API routes `/briefs`, `/briefs/{id}`, `/briefs/{id}/trace`, `/explain/{symbol}`, `/macro`, `/news/{symbol}`, `/llm/*` read routes, `brief.agent`, `brief.done`, `alert.sent` events; CLI `explain`, `agents list`, `llm presets|route|usage|test|models|eval`, `fetch news`, `scan --explain`; `tradeos demo` shows a brief and an alert offline. |

After each major change run the targeted tests; before each day's last commit run ruff, mypy and the full suite.

## Deferred (and why)

| Item | Why | Lands |
|---|---|---|
| Market specialists (Stocks, FX, Crypto, Commodities) | The exit criterion says all agents except the specialists; they need pack features and context data from Weeks 6-7. The router still names the specialist for the asset class and records it as `not built` | Weeks 6-7 |
| Scorecard, cut Week 2 items (`1w`/`1M`, `htf.py`, HMM, statistics) | Section 12 puts them in Weeks 5-8 and no Week 3 deliverable needs them | Later weeks |
| LiteLLM optional backend | Optional in the spec; the five native adapters are the deliverable | Not scheduled |
| FX/CFD lot conversion in sizing | Needs `instruments.yaml` pip values and profiles for those markets | Weeks 6-7 |
| Short sizing with borrow costs | `shorts.py` is Week 8; the mirror formulas exist and only run when a profile sets `allow_short` | Week 8 |
| Macro VIX, yield curve, credit, breadth | Day 24 | Week 5 |
| Auditor Deflated Sharpe, PBO, parameter stability | Day 36 | Week 8 |
| Real provider calls | No keys or network in this build; adapters are verified against fakes only | First real run by the user |
| Web app panels for briefs | Week 4 | Week 4 |
