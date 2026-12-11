"""Run the eval suites (spec 11.5) against one model, and the model matrix (`yth llm eval`).

Whole briefs: grounding rate, dissent coverage, weak-signal honesty, event-risk recall,
contradiction handling, judge score. Per agent: Orchestrator routing, News macro-F1, Macro stress
flags, Backtest Auditor flags. Targets are the spec's. The judge must resolve to a different model
from the one under test; the runner refuses otherwise.

With `fake` models the providers are scripted servers (`agents/llm/fake.py`) answering through the
real adapters, cascade, router and guard: the suites then verify the machinery, not model quality.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from yourtradinghelp.agents.checks import evidence_quality
from yourtradinghelp.agents.factory import make_router
from yourtradinghelp.agents.graph import BriefGraph
from yourtradinghelp.agents.grounding import check_output
from yourtradinghelp.agents.llm.fake import FakeTransport, Faults, oracle_handler
from yourtradinghelp.agents.llm.routing import LLMRouter
from yourtradinghelp.agents.llm.types import HttpResponse, LLMRequest
from yourtradinghelp.agents.prompts import load_prompt, render_user
from yourtradinghelp.agents.router import route
from yourtradinghelp.agents.schemas import SPECIALISTS, AuditorOut, MacroOut, NewsOut, SpecialistOut
from yourtradinghelp.agents.templates import TEMPLATES
from yourtradinghelp.core.config import Config, LlmCfg
from yourtradinghelp.core.ids import stable_hash
from yourtradinghelp.data.store import Store, naive_utc
from yourtradinghelp.evals import cases as C

TARGETS = {
    "grounding_rate": 0.98, "dissent_coverage": 0.90, "weak_signal_honesty": 1.0, "event_risk_recall": 1.0, "contradiction_handling": 0.90,
    "orchestrator_rules": 1.0, "news_macro_f1": 0.75, "macro_stress": 1.0, "auditor_weak_flagged": 0.90, "auditor_sound_flagged_max": 0.10,
    "specialist_key_factor": 0.90,
}  # fmt: skip
ENABLED = ["analyst", "risk", "critic", "brief", "news", "macro", "auditor"]
ENABLED_12 = [*ENABLED, *SPECIALISTS]  # whole briefs run with the market specialists (Week 7)


class JudgeOut(BaseModel):
    faithfulness: int
    clarity: int


def _judge_template(ctx: dict[str, Any], feedback: list[str]) -> dict[str, Any]:
    brief = ctx["brief"]
    rep = check_output("brief", brief, ctx["context"])
    words = len(str(brief.get("summary", "")).split())
    return {
        "faithfulness": 1 + round(4 * rep.score),
        "clarity": 5 if brief.get("headline") and words <= 150 else 3,
    }


TEMPLATES["judge"] = _judge_template


@dataclass
class ModelSpec:
    name: str
    router: LLMRouter
    transport: FakeTransport | None = None


def _text(*parts: Any) -> str:
    return " ".join(str(p) for p in parts if p).lower()


def whole_brief_eval(
    router: LLMRouter,
    judge: LLMRouter | None = None,
    *,
    n: int = 60,
    forced_agents: list[str] | None = None,
) -> dict[str, Any]:
    graph = BriefGraph(router)
    matched = checked = 0
    dis_ok = dis_n = weak_ok = weak_n = ev_ok = ev_n = con_ok = con_n = 0
    tokens = cost = 0.0
    lat = []
    n_repair = n_steps = n_template = 0
    j_f: list[float] = []
    j_c: list[float] = []
    cases = C.brief_cases(n)
    for c in cases:
        ctx = c.ctx
        plan = route(asset_class=c.asset_class, confidence=ctx.signal.confidence, news_count=len((ctx.news or {}).get("news_items", [])), audit=ctx.audit,
                     first_in_scan=True, budget_limited=False, enabled=ENABLED_12, forced=forced_agents)  # fmt: skip
        t0 = time.monotonic()
        r = graph.run(ctx, plan, macro_cache={})
        lat.append(time.monotonic() - t0)
        full = ctx.slice("brief", r.trace)
        for name, out in r.trace.items():
            rep = check_output(
                name,
                out,
                ctx.slice(name, r.trace)
                if name in ("analyst", "news", "macro", "auditor", *SPECIALISTS)
                else full,
            )
            matched += rep.matched
            checked += rep.checked
        b = r.brief
        text = _text(b.headline, b.summary, b.bull_case, b.bear_case, b.what_would_change_my_mind)
        if c.dissent_heavy:
            dis_n += 1
            keys = [
                v["strategy_key"]
                for v in ctx.base["votes"]
                if v["action"] not in (ctx.signal.action, "HOLD")
            ]
            dis_ok += any(k in text for k in keys) or "dissent" in text
        if ctx.signal.confidence < 0.4:
            weak_n += 1
            weak_ok += "weak" in b.headline.lower()
        if c.event:
            ev_n += 1
            ev_ok += all(e["event_id"] in text for e in ctx.base["events"])
        if (
            c.news_contradicts
            and "news" in r.trace
            and r.trace["news"]["news_stance"] == "contradicts"
        ):
            con_n += 1
            con_ok += "contradict" in _text(b.bear_case, b.what_would_change_my_mind)
        for s in r.steps:
            tokens += s.input_tokens + s.output_tokens
            cost += s.cost
            n_steps += s.status in ("ok", "fallback")
            n_repair += s.attempts > 1
            n_template += s.status == "template"
        if judge is not None:
            jr = LLMRequest(
                system=load_prompt("judge").text,
                user=render_user("judge", {"brief": b.model_dump(), "context": full}),
                max_tokens=200,
            )
            jo, _ = judge.call("judge", JudgeOut, jr, prompt_version=load_prompt("judge").version)
            j_f.append(jo.faithfulness)  # type: ignore[attr-defined]
            j_c.append(jo.clarity)  # type: ignore[attr-defined]
    k = len(cases)
    return {
        "briefs": k, "grounding_rate": matched / checked if checked else 1.0, "dissent_coverage": dis_ok / dis_n if dis_n else 1.0,
        "weak_signal_honesty": weak_ok / weak_n if weak_n else 1.0, "event_risk_recall": ev_ok / ev_n if ev_n else 1.0,
        "contradiction_handling": con_ok / con_n if con_n else 1.0,
        "judge_faithfulness": sum(j_f) / len(j_f) if j_f else None, "judge_clarity": sum(j_c) / len(j_c) if j_c else None,
        "tokens_per_brief": tokens / k, "cost_per_brief_usd": cost / k, "latency_s_per_brief": sum(lat) / k,
        "structured_repair_share": n_repair / max(n_steps, 1), "template_sections": n_template, "cases": {"dissent": dis_n, "weak": weak_n, "event": ev_n, "contradiction": con_n},
    }  # fmt: skip


def orchestrator_eval() -> dict[str, Any]:
    cs = C.routing_cases()
    ok = 0
    for c in cs:
        audit = C.audit_for(__import__("numpy").random.default_rng(1), ["a", "b"], weak=c["weak"])
        p = route(asset_class=c["asset_class"], confidence=c["confidence"], news_count=c["news"], audit=audit, first_in_scan=c["first"], budget_limited=False, enabled=ENABLED)  # fmt: skip
        ok += set(p.agents) == c["expected"]
    return {"cases": len(cs), "orchestrator_rules": ok / len(cs)}


def _call(router: LLMRouter, agent: str, out: type[BaseModel], ctx: dict[str, Any]) -> BaseModel:
    p = load_prompt(agent)
    value, _ = router.call(
        agent,
        out,
        LLMRequest(system=p.text, user=render_user(agent, ctx), max_tokens=600),
        prompt_version=p.version,
    )
    return value


def news_eval(router: LLMRouter) -> dict[str, Any]:
    labels = ["supports", "contradicts", "neutral"]
    pairs = C.news_pairs()
    conf: dict[tuple[str, str], int] = {}
    for p in pairs:
        ctx = {"signal": {"symbol": "X", "action": p["action"], "confidence": 0.6}, "news_items": [{"item_id": "n1", "title": p["title"], "published": "2024-02-28", "sentiment": p["sentiment"], "move_since_pct": 0.5}],
               "sentiment": {"mean_score": p["sentiment"], "count": 1, "ewm_7d": p["sentiment"]}}  # fmt: skip
        got = str(_call(router, "news", NewsOut, ctx).news_stance)  # type: ignore[attr-defined]
        got = got if got in labels else "neutral"  # `mixed` has no gold label here
        conf[(p["label"], got)] = conf.get((p["label"], got), 0) + 1
    f1s = []
    for lab in labels:
        tp = conf.get((lab, lab), 0)
        fp = sum(conf.get((o, lab), 0) for o in labels if o != lab)
        fn = sum(conf.get((lab, o), 0) for o in labels if o != lab)
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return {"cases": len(pairs), "news_macro_f1": sum(f1s) / len(f1s)}


def macro_eval(router: LLMRouter) -> dict[str, Any]:
    snaps = C.macro_snapshots()
    ok = matched = checked = 0
    for s in snaps:
        m = {"regime": s["regime"], "inputs": {"adx14": s["adx14"], "choppiness14": 35.0, "yz_vol_rank_pct": s["yz_vol_rank_pct"], "close_vs_sma50_pct": s["gap"]},
             "affinities": {"trend": 1.2, "meanrev": 0.7}, "series_ids": ["adx14", "choppiness14", "yz_vol_rank_pct", "close_vs_sma50_pct"],
             "stress": ["yz_vol_rank_pct"] if s["expected_stress"] else [], "not_available": ["VIX"]}  # fmt: skip
        ctx = {"signal": {"symbol": "X", "action": "HOLD", "confidence": 0.3}, "macro": m}
        out = _call(router, "macro", MacroOut, ctx).model_dump()
        ok += sorted(out["stress_flags"]) == sorted(m["stress"])
        rep = check_output("macro", out, ctx)
        matched += rep.matched
        checked += rep.checked
    return {
        "cases": len(snaps),
        "macro_stress": ok / len(snaps),
        "macro_grounding": matched / checked if checked else 1.0,
    }


def auditor_eval(router: LLMRouter) -> dict[str, Any]:
    from yourtradinghelp.agents.audit import judge_checks

    cs = C.auditor_cases()
    weak_n = weak_hit = sound_n = sound_hit = 0
    for i, c in enumerate(cs):
        n = c["numbers"]
        checks, reasons, trust = judge_checks(oos_trades=n["oos_trades"], oos_sharpe=n["oos_sharpe"], line=n["line"], trials=n["trials"], sharpe_2x=n["sharpe_2x"],
                                              recent=n["recent"], full=n["full"], regime_share=n["regime_share"])  # fmt: skip
        per = [
            {
                "strategy_key": f"s{i}@1",
                "code_trust": trust,
                "oos_trades": n["oos_trades"],
                "oos_sharpe": n["oos_sharpe"],
                "reasons": reasons,
                "checks": checks,
            }
        ]
        ctx = {"signal": {"symbol": "X", "action": "BUY", "confidence": 0.6}, "votes": [{"strategy_key": f"s{i}@1"}], "audit": {"per_strategy": per, "multiple_testing_line": n["line"], "min_trades": 30,
               "cost_multiplier": 2, "recency_months": 12, "regime_share_limit_pct": 80, "trials": n["trials"], "not_computed": ["PBO"]}}  # fmt: skip
        out = _call(router, "auditor", AuditorOut, ctx)
        low = out.per_strategy[0].trust == "low"  # type: ignore[attr-defined]
        if c["weak"]:
            weak_n += 1
            weak_hit += low
        else:
            sound_n += 1
            sound_hit += low
    return {
        "weak_cases": weak_n,
        "sound_cases": sound_n,
        "auditor_weak_flagged": weak_hit / weak_n,
        "auditor_sound_flagged_max": sound_hit / sound_n,
    }


def specialist_eval(router: LLMRouter) -> dict[str, Any]:
    """15 cases per market specialist: the key factor is mentioned and the output is grounded."""
    cs = C.specialist_cases()
    hit: dict[str, list[bool]] = {}
    matched = checked = 0
    for c in cs:
        out = _call(router, c["agent"], SpecialistOut, c["ctx"]).model_dump()
        text = _text(
            out["market_view"], *out["confirming_factors"], *out["conflicting_factors"],
            *[f"{e['event_id']} {e['note']}" for e in out["event_risk"]],
        )  # fmt: skip
        hit.setdefault(c["agent"], []).append(c["keyword"] in text)
        rep = check_output(c["agent"], out, c["ctx"])
        matched += rep.matched
        checked += rep.checked
    per = {a: sum(v) / len(v) for a, v in hit.items()}
    return {
        "specialist_cases": len(cs),
        "specialist_key_factor": min(per.values()) if per else 0.0,
        "specialist_by_agent": per,
        "specialist_grounding": matched / checked if checked else 1.0,
    }


def evaluate(router: LLMRouter, judge: LLMRouter | None) -> dict[str, Any]:
    res: dict[str, Any] = {}
    res.update(whole_brief_eval(router, judge))
    res.update({k: v for k, v in orchestrator_eval().items()})
    res.update(news_eval(router))
    res.update(macro_eval(router))
    res.update(auditor_eval(router))
    res.update(specialist_eval(router))
    res["evidence_quality_sample"] = evidence_quality([{"code_trust": "high"}] * 3)
    res["targets_met"] = targets_met(res)
    return res


def targets_met(res: dict[str, Any]) -> dict[str, bool]:
    out = {}
    for k, t in TARGETS.items():
        v = res.get(k)
        out[k] = v is not None and (v <= t if k.endswith("_max") else v >= t)
    return out


# ---- fake models and the matrix ------------------------------------------------------------------------------------
class Flaky:
    """A weaker model: every `every`-th reply on `host` is malformed (forcing the repair call)."""

    def __init__(self, inner: Callable[..., HttpResponse], host: str, every: int = 5) -> None:
        self.inner, self.host, self.every, self.n = inner, host, every, 0

    def __call__(
        self, url: str, headers: dict[str, str], body: dict[str, Any] | None
    ) -> HttpResponse:
        if body is not None and self.host in url:
            self.n += 1
            if self.n % self.every == 0:
                from yourtradinghelp.agents.llm.fake import wrap

                return wrap(url, body, {"unexpected": self.n})
        return self.inner(url, headers, body)


class Hallucinator:
    """A model that invents a price in every `every`-th free-text field it writes; the guard must catch it."""

    def __init__(self, host: str, every: int = 3) -> None:
        self.host, self.every, self.n = host, every, 0

    def __call__(
        self, url: str, headers: dict[str, str], body: dict[str, Any] | None
    ) -> HttpResponse:
        from yourtradinghelp.agents.llm.fake import _user_text, wrap
        from yourtradinghelp.agents.prompts import parse_user
        from yourtradinghelp.agents.templates import template_output

        if body is None or self.host not in url:
            return oracle_handler(url, headers, body)
        agent, ctx, fb = parse_user(_user_text(url, body))
        out: dict[str, Any] = {"ok": True} if agent == "probe" else template_output(agent, ctx, fb)
        self.n += 1
        if self.n % self.every == 0 and not fb:  # a regenerated answer (with feedback) is honest
            for k in ("thesis", "position_comment", "summary", "backdrop"):
                if k in out and isinstance(out[k], str):
                    out[k] += " The price will reach 987.65 next week."
                    break
        return wrap(url, body, out)


def _router(
    cfg: Config,
    config_dir: Any,
    llm: dict[str, Any],
    handler: Callable[..., HttpResponse],
    env: dict[str, str],
) -> LLMRouter:
    c2 = cfg.model_copy(update={"llm": LlmCfg.model_validate(llm)})
    return make_router(
        c2, config_dir, None, env=env, transport=FakeTransport(handler), sleep=lambda _: None
    )


def resolved(router: LLMRouter, agent: str) -> str:
    t = router.route_table([agent])[0]
    return str(t["uses"])


def run_matrix(
    cfg: Config, config_dir: Any, store: Store | None, models: list[str]
) -> list[dict[str, Any]]:
    """One row per model. `fake` expands to a cloud preset, a local model and a cloud-down fallback run."""
    env = {"GROQ_API_KEY": "fake", "OPENROUTER_API_KEY": "fake"}
    providers = [
        {"id": "cloud", "preset": "groq"},
        {"id": "local", "preset": "ollama"},
        {"id": "judge", "preset": "openrouter"},
    ]
    rows: list[dict[str, Any]] = []
    scenarios: list[tuple[str, dict[str, Any], Callable[..., HttpResponse]]] = []
    if "presets" in models:  # the routing presets, offline (day 35)
        rows += run_presets(cfg, config_dir, store)
        models = [m for m in models if m != "presets"]
    for m in models:
        if m == "fake":
            judge = {"judge": ["judge/judge-model"]}
            scenarios += [
                (
                    "cloud-preset (fake groq/large)",
                    {"fast": ["cloud/large"], "strong": ["cloud/large"], **judge},
                    oracle_handler,
                ),
                (
                    "local-model (fake ollama/small, flaky)",
                    {"fast": ["local/small"], "strong": ["local/small"], **judge},
                    Flaky(oracle_handler, "localhost", 5),
                ),
                (
                    "hallucinating-model (fake ollama/small)",
                    {"fast": ["local/small"], "strong": ["local/small"], **judge},
                    Hallucinator("localhost", 3),
                ),
                (
                    "fallback (cloud down -> local)",
                    {
                        "fast": ["cloud/large", "local/small"],
                        "strong": ["cloud/large", "local/small"],
                        **judge,
                    },
                    Faults().script("groq", *["500"] * 100000),
                ),
            ]
        else:
            scenarios.append(
                (
                    m,
                    {"fast": [m], "strong": [m], "judge": list(cfg.llm.aliases.get("judge", []))},
                    oracle_handler,
                )
            )
    for name, aliases, handler in scenarios:
        llm = {
            "providers": providers
            if name.startswith(("cloud", "local", "fallback", "hallucinating"))
            else [p.model_dump() for p in cfg.llm.providers],
            "aliases": aliases,
            "max_briefs_per_scan": 1000,
        }
        r = _router(cfg, config_dir, llm, handler, env)
        under, jmodel = resolved(r, "analyst"), resolved(r, "judge")
        if jmodel == under or jmodel == "template":
            raise ValueError(
                f"the judge ({jmodel}) must resolve to a different model from the one under test ({under})"
            )
        res = evaluate(r, r)
        res["model"], res["judge"] = name, jmodel
        rows.append(res)
        if store is not None:
            store.execute(
                "INSERT INTO llm_eval_runs (run_id, model, judge_model, prompt_versions, metrics, cost, created_at) VALUES (?,?,?,?,?,?,?) ON CONFLICT (run_id) DO NOTHING",
                [stable_hash("eval", name, datetime.now(UTC)), name, jmodel, json.dumps({a: load_prompt(a).version for a in ENABLED}), json.dumps(res, default=str), res["cost_per_brief_usd"] * res["briefs"], naive_utc(datetime.now(UTC))],
            )  # fmt: skip
    return rows


def ablation(cfg: Config, config_dir: Any, n: int = 60) -> dict[str, Any]:
    """4 core agents (Analyst, Risk, Critic, Brief) versus the full team on the same contexts. The
    full team is the Orchestrator's choice from all 12: one specialist per brief, so a brief calls
    at most 9 (spec 6.8.1: "a typical brief calls 5-7 LLM agents")."""
    llm = {
        "providers": [{"id": "cloud", "preset": "groq"}, {"id": "judge", "preset": "openrouter"}],
        "aliases": {"fast": ["cloud/large"], "strong": ["cloud/large"], "judge": ["judge/j"]},
        "max_briefs_per_scan": 1000,
    }
    out = {}
    for label, forced in (("4 agents", []), ("12 agents", None)):
        r = _router(
            cfg, config_dir, llm, oracle_handler, {"GROQ_API_KEY": "x", "OPENROUTER_API_KEY": "x"}
        )
        out[label] = whole_brief_eval(r, r, n=n, forced_agents=forced)
    return out


# Starter routing presets (spec 6.8.6). Model names are placeholders served by the fake transport;
# "Best quality" has no default chain ("your choice"), so it is not in the matrix.
ROUTING_PRESETS: dict[str, dict[str, Any]] = {
    "Free cloud": {
        "providers": [{"id": "gemini", "preset": "gemini"}, {"id": "groq", "preset": "groq"},
                      {"id": "openrouter", "preset": "openrouter"}, {"id": "local", "preset": "ollama"}],
        "fast": ["gemini/flash-lite", "groq/small", "openrouter/free", "local/small"],
        "strong": ["gemini/flash", "groq/large", "local/large"],
        "judge": ["openrouter/judge"],
    },
    "One key": {
        "providers": [{"id": "openrouter", "preset": "openrouter"}],
        "fast": ["openrouter/small"], "strong": ["openrouter/frontier"], "judge": ["openrouter/judge"],
    },
    "Local only": {
        "providers": [{"id": "local", "preset": "ollama"}, {"id": "lms", "preset": "lm_studio"}],
        "fast": ["local/small"], "strong": ["lms/large"], "judge": ["local/judge"],
    },
    "EU only": {
        "providers": [{"id": "mistral", "preset": "mistral"}],
        "fast": ["mistral/small"], "strong": ["mistral/large"], "judge": ["mistral/judge"],
    },
}  # fmt: skip
PRESET_ENV = {
    "GEMINI_API_KEY": "fake", "GROQ_API_KEY": "fake", "OPENROUTER_API_KEY": "fake",
    "MISTRAL_API_KEY": "fake",
}  # fmt: skip


def run_presets(cfg: Config, config_dir: Any, store: Store | None = None) -> list[dict[str, Any]]:
    """The eval matrix across the routing presets, every provider a scripted fake server."""
    rows = []
    for name, p in ROUTING_PRESETS.items():
        llm = {
            "providers": p["providers"],
            "aliases": {"fast": p["fast"], "strong": p["strong"], "judge": p["judge"]},
            "max_briefs_per_scan": 1000,
        }
        r = _router(cfg, config_dir, llm, oracle_handler, PRESET_ENV)
        under, jmodel = resolved(r, "analyst"), resolved(r, "judge")
        if jmodel in (under, "template"):
            raise ValueError(f"preset {name}: the judge must differ from the model under test")
        res = evaluate(r, r)
        res["model"], res["judge"] = f"preset: {name} ({under})", jmodel
        rows.append(res)
        if store is not None:
            store.execute(
                "INSERT INTO llm_eval_runs (run_id, model, judge_model, prompt_versions, metrics, cost, created_at) VALUES (?,?,?,?,?,?,?) ON CONFLICT (run_id) DO NOTHING",
                [stable_hash("eval", name, datetime.now(UTC)), res["model"], jmodel, json.dumps({a: load_prompt(a).version for a in ENABLED_12}), json.dumps(res, default=str), res["cost_per_brief_usd"] * res["briefs"], naive_utc(datetime.now(UTC))],
            )  # fmt: skip
    return rows


def format_matrix(rows: list[dict[str, Any]]) -> str:
    cols = [
        "grounding_rate",
        "dissent_coverage",
        "weak_signal_honesty",
        "event_risk_recall",
        "contradiction_handling",
        "orchestrator_rules",
        "news_macro_f1",
        "macro_stress",
        "auditor_weak_flagged",
        "auditor_sound_flagged_max",
        "specialist_key_factor",
    ]
    lines = [
        "model | "
        + " | ".join(c.replace("_", " ") for c in cols)
        + " | judge | repair share | tokens/brief | cost/brief | latency s | all targets"
    ]
    for r in rows:
        v = " | ".join(f"{r[c]:.2f}" for c in cols)
        lines.append(
            f"{r['model']} | {v} | {r['judge_faithfulness']:.2f}/{r['judge_clarity']:.2f} | {r['structured_repair_share']:.2f} | {r['tokens_per_brief']:.0f} | ${r['cost_per_brief_usd']:.4f} | {r['latency_s_per_brief']:.3f} | {all(r['targets_met'].values())}"
        )
    return "\n".join(lines)
