"""Week 3 routes (spec 8.2): briefs, explain, macro, news, agents and the read side of `/llm/*`.

`register` is called from `create_app` with the authenticated-engine dependency, so every route
here needs the same token as the rest of the API. Key values are never returned.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query

from yourtradinghelp.agents.briefs import brief_trace, get_brief, latest_brief, load_macro
from yourtradinghelp.agents.llm.registry import search_presets
from yourtradinghelp.agents.llm.types import LLMError
from yourtradinghelp.agents.prompts import load_prompt
from yourtradinghelp.agents.router import BUILT_SPECIALISTS
from yourtradinghelp.agents.schemas import AGENT_NAMES
from yourtradinghelp.api.jobs import JobContext
from yourtradinghelp.api.models import JobRef
from yourtradinghelp.data.news.collect import news_for, parse_window
from yourtradinghelp.pipeline import explain_latest

BUILT = {
    "orchestrator",
    "analyst",
    "risk",
    "critic",
    "brief",
    "news",
    "macro",
    "auditor",
    *BUILT_SPECIALISTS,
}


def clean(v: Any) -> Any:
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [clean(x) for x in v]
    return v


def register(app: FastAPI, p: str, auth: Callable[..., Any]) -> None:
    E = Depends(auth)

    @app.get(f"{p}/briefs", tags=["agents"])
    def briefs(symbol: str, profile: str | None = None, eng: Any = E) -> dict[str, Any]:
        b = latest_brief(eng.store, symbol, eng.profile(profile).id if profile else None)
        if b is None:
            raise HTTPException(404, f"no brief for {symbol}; run: yth explain {symbol}")
        return clean(b)  # type: ignore[no-any-return]

    @app.get(f"{p}/briefs/{{brief_id}}", tags=["agents"])
    def brief_by_id(brief_id: str, eng: Any = E) -> dict[str, Any]:
        b = get_brief(eng.store, brief_id)
        if b is None:
            raise HTTPException(404, "unknown brief")
        return clean(b)  # type: ignore[no-any-return]

    @app.get(f"{p}/briefs/{{brief_id}}/trace", tags=["agents"])
    def trace(brief_id: str, eng: Any = E) -> dict[str, Any]:
        t = brief_trace(eng.store, brief_id)
        if t is None:
            raise HTTPException(404, "unknown brief")
        return clean(t)  # type: ignore[no-any-return]

    @app.post(f"{p}/explain/{{symbol}}", status_code=202, response_model=JobRef, tags=["agents"])
    def explain(
        symbol: str, agents: str | None = None, profile: str | None = None, eng: Any = E
    ) -> JobRef:
        pr = eng.profile(profile)
        forced = [a.strip() for a in agents.split(",") if a.strip()] if agents else None
        bad = [a for a in forced or [] if a not in AGENT_NAMES]
        if bad:
            raise HTTPException(422, f"unknown agents {bad}; known: {list(AGENT_NAMES)}")
        if (
            eng.store.query_one(
                "SELECT 1 FROM ensemble_signals WHERE profile_id=? AND symbol=? LIMIT 1",
                [pr.id, symbol],
            )
            is None
        ):
            raise HTTPException(404, f"no signal for {symbol} in profile {pr.id}; run a scan first")

        def job(ctx: JobContext) -> str:
            r = explain_latest(
                eng.store,
                eng.cfg,
                pr,
                symbol,
                eng.llm,
                emit=eng.bus.publish,
                forced_agents=forced,
                progress=ctx.progress,
            )
            return str(r.brief_id)

        jid = eng.runner.submit(
            "brief", {"symbol": symbol, "profile": pr.id, "agents": forced}, job
        )
        return JobRef(job_id=jid, note="the brief id arrives in the finished job's result_ref")

    @app.get(f"{p}/macro", tags=["agents"])
    def macro(profile: str | None = None, eng: Any = E) -> dict[str, Any]:
        m = load_macro(eng.store, eng.profile(profile).id)
        if m is None:
            raise HTTPException(404, "no Macro & Regime snapshot yet; run a scan with explain")
        return clean(m)  # type: ignore[no-any-return]

    @app.get(f"{p}/news/{{symbol}}", tags=["agents"])
    def news(symbol: str, days: int = Query(7, ge=1, le=60), eng: Any = E) -> dict[str, Any]:
        items = news_for(eng.store, symbol, datetime.now(UTC), parse_window(f"{days}d"), 50)
        return {
            "symbol": symbol,
            "items": [{k: v for k, v in i.items() if k != "published_ts"} for i in items],
        }

    @app.get(f"{p}/agents", tags=["agents"])
    def agents_list(eng: Any = E) -> list[dict[str, Any]]:
        out = []
        for a in AGENT_NAMES:
            try:
                ver = "rules" if a == "orchestrator" else load_prompt(a).version
            except FileNotFoundError:
                ver = None
            out.append({"agent": a, "built": a in BUILT, "enabled": a in eng.cfg.llm.enabled_agents,
                        "alias": eng.llm.alias_for(a), "prompt_version": ver})  # fmt: skip
        return out

    @app.get(f"{p}/llm/presets", tags=["llm"])
    def llm_presets(search: str = "", eng: Any = E) -> list[dict[str, Any]]:
        pr = eng.llm.reg.presets
        return [
            {
                "id": n,
                **{k: v for k, v in pr[n].items() if k != "key_env"},
                "key_name": pr[n].get("key_env"),
            }
            for n in search_presets(pr, search)
        ]

    @app.get(f"{p}/llm/providers", tags=["llm"])
    def llm_providers(eng: Any = E) -> list[dict[str, Any]]:
        r = eng.llm
        return [
            {"id": v.id, "preset": v.preset, "protocol": v.protocol, "local": v.local, "status": v.status,
             "key_name": v.key_env, "base_url": v.base_url, "degraded": r.breakers[v.id].degraded}
            for v in r.reg.providers.values()
        ]  # fmt: skip

    @app.post(f"{p}/llm/providers/{{provider_id}}/test", tags=["llm"])
    def llm_test(provider_id: str, model: str, eng: Any = E) -> dict[str, Any]:
        if provider_id not in eng.llm.reg.providers:
            raise HTTPException(404, "unknown provider")
        return eng.llm.probe(provider_id, model)  # type: ignore[no-any-return]

    @app.get(f"{p}/llm/providers/{{provider_id}}/models", tags=["llm"])
    def llm_models(provider_id: str, eng: Any = E) -> list[dict[str, Any]]:
        if provider_id not in eng.llm.reg.providers:
            raise HTTPException(404, "unknown provider")
        try:
            ms = eng.llm.reg.discover(provider_id)
        except LLMError as e:
            raise HTTPException(502, f"{e.kind}: {e}") from e
        return [
            {
                "id": m.id,
                "context_window": m.context_window,
                "price_in": m.price_in,
                "price_out": m.price_out,
            }
            for m in ms
        ]

    @app.get(f"{p}/llm/routing", tags=["llm"])
    def llm_routing(eng: Any = E) -> dict[str, Any]:
        c = eng.cfg.llm
        return {
            "local_only": c.local_only, "allowed_providers": c.allowed_providers, "aliases": c.aliases, "agents": c.agents,
            "limits": c.limits, "budget": c.budget.model_dump(), "router": c.router,
            "resolved": eng.llm.route_table([a for a in AGENT_NAMES if a in c.enabled_agents and a != "orchestrator"]),
        }  # fmt: skip

    @app.get(f"{p}/llm/usage", tags=["llm"])
    def llm_usage(
        from_: date | None = Query(None, alias="from"), to: date | None = None, eng: Any = E
    ) -> dict[str, Any]:
        d1 = to or datetime.now(UTC).date()
        d0 = from_ or d1.replace(day=1)
        rep, ag = eng.llm.usage.report(d0, d1), eng.llm.usage.by_agent(d0, d1)
        return {
            "from": str(d0), "to": str(d1),
            "by_provider_model_day": clean(json.loads(rep.to_json(orient="records", date_format="iso"))),
            "by_agent": clean(json.loads(ag.to_json(orient="records"))),
            "month_spend_usd": eng.llm.usage.spend_month_usd(), "monthly_cap": eng.cfg.llm.budget.monthly_cap,
            "currency": eng.cfg.llm.budget.currency, "usd_rate": eng.cfg.llm.budget.usd_rate,
            "briefs_today": eng.llm.usage.briefs_today(), "max_briefs_per_day": eng.cfg.llm.max_briefs_per_day,
            "max_briefs_per_scan": eng.cfg.llm.max_briefs_per_scan,
        }  # fmt: skip
