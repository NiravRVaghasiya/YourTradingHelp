"""The agent graph (spec 6.8.2): context -> Orchestrator rules -> parallel fan-out -> Risk -> Critic
-> (one revision of one agent) -> Brief -> grounding guard -> `agent_briefs`.

LangGraph is not used (deviation 52): the graph is five fixed steps, so a small executor over a
thread pool gives the same fan-out, fan-in and revise loop with no extra dependency.

Failure handling (spec 6.8.2, 6.8.5):
  * an output that fails the grounding guard is regenerated once with the guard's messages; a
    second failure replaces the section with its template and marks it ungrounded;
  * an agent that raises is left out and recorded in `missing_agents`; if Analyst, Risk, Critic
    or Brief fails, the whole brief is the template brief;
  * the Critic can send ONE agent back for ONE revision, checked by the guard only; if the
    revision changed something Risk consumed, Risk runs once more.
Agents never touch signals, sizing or the alert's action.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from yourtradinghelp.agents.checks import critic_code_issues, critic_verdict, evidence_quality
from yourtradinghelp.agents.context import AgentContext
from yourtradinghelp.agents.grounding import check_brief_rules, check_output
from yourtradinghelp.agents.llm.routing import LLMRouter
from yourtradinghelp.agents.llm.types import LLMRequest
from yourtradinghelp.agents.llm.usage import StepRecord
from yourtradinghelp.agents.prompts import load_prompt, render_user
from yourtradinghelp.agents.router import RoutePlan
from yourtradinghelp.agents.schemas import OUTPUT_MODELS, AgentBrief
from yourtradinghelp.agents.templates import template_output
from yourtradinghelp.core.ids import stable_hash

log = logging.getLogger(__name__)
Emit = Callable[[str, dict[str, Any]], object]
REQUIRED = ("analyst", "risk", "critic", "brief")


@dataclass
class BriefResult:
    brief_id: str
    symbol: str
    profile_id: str
    scan_id: str
    ts: Any
    brief: AgentBrief
    provider: str
    agents_called: list[str]
    missing_agents: list[str]
    grounded: bool
    critic_verdict: str
    evidence_quality: str
    budget_limited: bool
    prompt_versions: dict[str, str]
    steps: list[StepRecord] = field(default_factory=list)
    trace: dict[str, Any] = field(default_factory=dict)
    ungrounded: list[str] = field(default_factory=list)


def brief_id_for(scan_id: str, profile_id: str, symbol: str) -> str:
    return stable_hash("brief", scan_id, profile_id, symbol)


def trim_slice(sl: dict[str, Any], max_chars: int) -> tuple[dict[str, Any], bool]:
    """Drop the lowest-priority fields first until the slice fits (spec 6.8.6 Context limits)."""
    if len(json.dumps(sl, default=str)) <= max_chars:
        return sl, False
    out = json.loads(json.dumps(sl, default=str))
    for v in out.get("votes", []):
        v.pop("evidence", None)
    if len(json.dumps(out)) > max_chars and "news_items" in out:
        out["news_items"] = out["news_items"][:8]
    if len(json.dumps(out)) > max_chars and "votes" in out:
        out["votes"] = sorted(out["votes"], key=lambda v: -float(v.get("weight") or 0))[:8]
    for k in ("leaderboard", "features"):
        if len(json.dumps(out)) > max_chars:
            out.pop(k, None)
    return out, True


class BriefGraph:
    def __init__(
        self,
        llm: LLMRouter,
        *,
        emit: Emit | None = None,
        max_workers: int = 4,
        max_context_chars: int = 24_000,
    ) -> None:
        self.llm, self.emit = llm, emit or (lambda *_: None)
        self.max_workers, self.max_chars = max_workers, max_context_chars

    # ---- one agent -----------------------------------------------------------------------
    def _agent(
        self,
        name: str,
        sl: dict[str, Any],
        steps: list[StepRecord],
        ungrounded: list[str],
        *,
        feedback: list[str] | None = None,
        attempts: int = 2,
        brief_rules: bool = False,
    ) -> tuple[dict[str, Any], float]:
        prompt, model = load_prompt(name), OUTPUT_MODELS[name]
        fb = list(feedback or [])
        score = 1.0
        for _ in range(attempts):
            trimmed, _was = trim_slice(sl, self.max_chars)
            req = LLMRequest(
                system=prompt.text,
                user=render_user(name, trimmed, fb),
                max_tokens=900,
                meta={"agent": name},
            )
            out, step = self.llm.call(name, model, req, prompt_version=prompt.version)
            d = out.model_dump()
            rep = check_output(name, d, sl)
            if brief_rules:
                rep.rule_violations += check_brief_rules(d, sl)
            score = rep.score if rep.ok else min(rep.score, 0.99)
            if rep.ok:
                step.output = d
                steps.append(step)
                return d, score
            step.status, step.error_class = "failed", "grounding"
            step.output = d
            steps.append(step)
            fb = rep.messages()
        # second failure: the template version of this section, marked ungrounded
        d = template_output(name, sl, fb)
        ungrounded.append(name)
        steps.append(
            StepRecord(
                agent=name,
                alias=self.llm.alias_for(name),
                provider_id="demo",
                protocol="demo",
                model_requested="template",
                model_returned="template",
                structured_mode="template",
                prompt_version=prompt.version,
                status="template",
                error_class="grounding",
                output=d,
            )  # fmt: skip
        )
        return d, 1.0

    def _safe(self, name: str, fn: Callable[[], Any], missing: list[str]) -> Any:
        try:
            return fn()
        except Exception as e:  # an agent that raises is a gap, not a crash (spec 6.8.2)
            log.warning("agent %s failed: %s", name, e)
            missing.append(name)
            return None

    # ---- the whole brief ---------------------------------------------------------------------
    def run(
        self,
        ctx: AgentContext,
        plan: RoutePlan,
        *,
        macro_cache: dict[str, dict[str, Any]] | None = None,
    ) -> BriefResult:
        cache = macro_cache if macro_cache is not None else {}
        bid = brief_id_for(ctx.scan_id, ctx.profile_id, ctx.symbol)
        if plan.budget_limited:
            return self._template_brief(ctx, plan, bid)
        steps: list[StepRecord] = []
        ungrounded: list[str] = []
        missing: list[str] = []
        findings: dict[str, dict[str, Any]] = {}
        called = ["orchestrator"]
        cache_key = f"{ctx.profile_id}:{ctx.scan_id}"

        def announce(agent: str, section: dict[str, Any]) -> None:
            st = next((s for s in reversed(steps) if s.agent == agent), None)
            self.emit("brief.agent", {
                "brief_id": bid, "symbol": ctx.symbol, "agent": agent,
                "status": st.status if st else "cached", "provider": st.provider_id if st else "cache",
                "input_tokens": st.input_tokens if st else 0, "output_tokens": st.output_tokens if st else 0,
                "latency_ms": st.latency_ms if st else 0, "section": section,
                "model": (st.model_returned or st.model_requested) if st else "",
                "fallback_from": st.fallback_from if st else None, "cost": st.cost if st else 0.0,
                "currency": st.currency if st else "USD",
            })  # fmt: skip

        fan = [a for a in plan.agents if not (a == "macro" and cache_key in cache)]
        if cache_key in cache:  # the Macro view is shared by every brief of this scan
            findings["macro"] = cache[cache_key]
            called.append("macro")

        def work(name: str) -> tuple[str, dict[str, Any] | None]:
            d = self._safe(
                name, lambda: self._agent(name, ctx.slice(name), steps, ungrounded)[0], missing
            )
            if d is not None:
                announce(name, d)
            return name, d

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            for name, d in ex.map(work, fan):
                if d is not None:
                    findings[name] = d
                    called.append(name)
        if "macro" in findings and cache_key not in cache:
            cache[cache_key] = findings["macro"]
        if "analyst" not in findings:
            return self._template_brief(ctx, plan, bid, missing=missing)

        def run_risk() -> dict[str, Any]:
            return self._agent("risk", ctx.slice("risk", findings), steps, ungrounded)[0]

        risk = self._safe("risk", run_risk, missing)
        if risk is None:
            return self._template_brief(ctx, plan, bid, missing=missing)
        findings["risk"] = risk
        announce("risk", risk)
        called.append("risk")

        # Critic: issues are computed in code, the model phrases them; one revision at most
        crit_ctx = ctx.slice("critic", findings)
        crit_ctx["code_issues"] = [i.text for i in critic_code_issues(crit_ctx)]
        critic = self._safe(
            "critic", lambda: self._agent("critic", crit_ctx, steps, ungrounded)[0], missing
        )
        if critic is None:
            return self._template_brief(ctx, plan, bid, missing=missing)
        called.append("critic")
        # issues found in code cannot be waved through by a model: the stricter verdict wins
        code_verdict, code_issues, code_target = critic_verdict(crit_ctx)
        if code_verdict == "revise" and critic["verdict"] != "revise":
            critic = {**critic, "verdict": "revise", "revise_target": code_target}
        elif code_verdict == "weak_signal" and critic["verdict"] == "pass":
            critic = {**critic, "verdict": "weak_signal"}
        critic = {
            **critic,
            "issues": list(dict.fromkeys([*critic.get("issues", []), *code_issues])),
        }
        verdict = critic["verdict"]
        target = critic.get("revise_target")
        if verdict == "revise" and target in findings and target not in ("critic", "brief"):
            issues = [i for i in critic["issues"] if str(target) in i] or critic["issues"]
            sl = ctx.slice("risk", findings) if target == "risk" else ctx.slice(target, findings)
            revised = self._safe(
                target,
                lambda: self._agent(target, sl, steps, ungrounded, feedback=issues, attempts=1)[0],
                missing,
            )
            if revised is not None:
                findings[target] = revised
                announce(target, revised)
                if target != "risk":  # Risk consumed it: run Risk once more
                    r2 = self._safe("risk", run_risk, missing)
                    if r2 is not None:
                        findings["risk"] = r2
                        announce("risk", r2)
            crit_ctx = ctx.slice("critic", findings)
            crit_ctx["code_issues"] = [i.text for i in critic_code_issues(crit_ctx)]
            critic = {**critic, "issues": crit_ctx["code_issues"] or critic["issues"]}
        findings["critic"] = critic
        announce("critic", critic)

        bsl = ctx.slice("brief", findings)
        res = self._safe(
            "brief", lambda: self._agent("brief", bsl, steps, ungrounded, brief_rules=True), missing
        )
        if res is None:
            return self._template_brief(ctx, plan, bid, missing=missing)
        bd, score = res
        called.append("brief")
        announce("brief", bd)
        for name in ungrounded:
            log.info("section %s replaced by its template (guard failed twice)", name)
        quality = bd["evidence_quality"]
        brief = AgentBrief(**bd, agents_called=called, grounding_score=round(score, 4))
        providers = sorted(
            {s.provider_id for s in steps if s.status in ("ok", "fallback") and s.provider_id}
        )
        result = BriefResult(
            bid, ctx.symbol, ctx.profile_id, ctx.scan_id, ctx.signal.ts, brief, "+".join(providers) or "demo", called,
            sorted(set(missing) | ({plan.specialist} if plan.specialist_missing and plan.specialist else set())),
            not ungrounded, str(critic["verdict"]), str(quality), False,
            {s.agent: s.prompt_version for s in steps if s.prompt_version}, steps, dict(findings), sorted(set(ungrounded)),
        )  # fmt: skip
        self.emit(
            "brief.done",
            {
                "brief_id": bid,
                "symbol": ctx.symbol,
                "headline": brief.headline,
                "grounded": result.grounded,
            },
        )
        return result

    def _template_brief(
        self, ctx: AgentContext, plan: RoutePlan, bid: str, *, missing: list[str] | None = None
    ) -> BriefResult:
        """No LLM at all: the four required agents' templates (budget cap, or a required agent failed)."""
        findings: dict[str, dict[str, Any]] = {}
        findings["analyst"] = template_output("analyst", ctx.slice("analyst"))
        if ctx.audit:
            findings["auditor"] = template_output("auditor", ctx.slice("auditor"))
        findings["risk"] = template_output("risk", ctx.slice("risk", findings))
        crit_ctx = ctx.slice("critic", findings)
        crit_ctx["code_issues"] = [i.text for i in critic_code_issues(crit_ctx)]
        findings["critic"] = template_output("critic", crit_ctx)
        bd = template_output("brief", ctx.slice("brief", findings))
        called = [
            "orchestrator",
            "analyst",
            *(["auditor"] if "auditor" in findings else []),
            "risk",
            "critic",
            "brief",
        ]
        brief = AgentBrief(**bd, agents_called=called, grounding_score=1.0)
        steps = [
            StepRecord(agent=a, provider_id="demo", protocol="demo", model_requested="template", model_returned="template",
                       structured_mode="template", status="template", output=findings.get(a, bd), prompt_version=load_prompt(a).version)
            for a in called if a != "orchestrator"
        ]  # fmt: skip
        res = BriefResult(
            bid, ctx.symbol, ctx.profile_id, ctx.scan_id, ctx.signal.ts, brief, "demo", called, sorted(set(missing or [])),
            True, str(findings["critic"]["verdict"]), brief.evidence_quality, plan.budget_limited,
            {s.agent: s.prompt_version for s in steps}, steps, findings, [],
        )  # fmt: skip
        self.emit(
            "brief.done",
            {"brief_id": bid, "symbol": ctx.symbol, "headline": brief.headline, "grounded": True},
        )
        return res


__all__ = ["BriefGraph", "BriefResult", "brief_id_for", "evidence_quality"]
