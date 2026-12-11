"""Checks computed in code, never by a model: the Critic's issue list and the Auditor's trust
levels. The LLM only phrases what these functions found (spec 6.8.4, 6.8.5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from yourtradinghelp.agents.grounding import check_output

OVERCONFIDENT = ("certain", "guarantee", "guaranteed", "definitely", "cannot fail", "strongly")
SPECIALISTS = ("stocks", "fx", "crypto", "commodities")


@dataclass
class Issue:
    text: str
    target: str | None = None  # agent to send back for a revision
    revise: bool = False


def critic_code_issues(ctx: dict[str, Any]) -> list[Issue]:
    sig = ctx["signal"]
    findings: dict[str, dict[str, Any]] = ctx.get("findings", {})
    issues: list[Issue] = []
    # 1. unsupported claims: every finding against the whole critic slice
    base = {k: v for k, v in ctx.items() if k not in ("findings", "code_issues")}
    for name, out in sorted(findings.items()):
        rep = check_output(name, out, {**base, "findings": {}})
        # a finding may quote other findings (risk uses news and audit): index those too
        if not rep.ok:
            rep = check_output(
                name, out, {**base, "findings": {k: v for k, v in findings.items() if k != name}}
            )
        if not rep.ok:
            issues.append(
                Issue(f"{name}: unsupported claim ({'; '.join(rep.messages()[:2])})", name, True)
            )
    # 2. overconfidence
    analyst = findings.get("analyst")
    if analyst and float(sig["confidence"]) < 0.5:
        text = str(analyst.get("thesis", "")).lower()
        hit = [w for w in OVERCONFIDENT if w in text]
        if hit:
            issues.append(
                Issue(
                    f"analyst: overconfident wording ({hit[0]}) at confidence {sig['confidence']}",
                    "analyst",
                    True,
                )
            )
    # 3. ignored dissent
    if (
        analyst
        and float(sig.get("dissent_weight_pct", 0.0)) >= 30.0
        and not analyst.get("dissenting_votes")
    ):
        issues.append(
            Issue(
                "analyst: dissent holds 30% or more of the weight but is not named", "analyst", True
            )
        )
    # 4. contradictions between agents (allowed when the brief mentions them)
    news = findings.get("news")
    if news and sig["action"] in ("BUY", "SELL") and news.get("news_stance") == "contradicts":
        issues.append(
            Issue(
                f"contradiction: the news contradicts the {sig['action']} signal; the brief must mention it"
            )
        )
    for ev in ctx.get("events", []):
        if sig["action"] == "BUY" and float(ev.get("trading_days_away", 99)) <= 3:
            issues.append(
                Issue(
                    f"contradiction: event {ev.get('event_id')} is close; the brief must mention it"
                )
            )
    audit = findings.get("auditor")
    if audit and audit.get("evidence_quality") == "weak" and float(sig["confidence"]) >= 0.6:
        issues.append(
            Issue(
                "contradiction: high confidence rests on weak backtest evidence; the brief must say so"
            )
        )
    return issues


def critic_verdict(ctx: dict[str, Any]) -> tuple[str, list[str], str | None]:
    issues = critic_code_issues(ctx)
    todo = [i for i in issues if i.revise]
    if todo:
        return "revise", [i.text for i in issues], todo[0].target
    if float(ctx["signal"]["confidence"]) < 0.4:
        return "weak_signal", [i.text for i in issues], None
    return "pass", [i.text for i in issues], None


def evidence_quality(per_strategy: list[dict[str, Any]]) -> str:
    """Overall quality from the per-strategy trust levels computed in code."""
    if not per_strategy:
        return "weak"
    n = len(per_strategy)
    low = sum(1 for p in per_strategy if p.get("code_trust", p.get("trust")) == "low")
    high = sum(1 for p in per_strategy if p.get("code_trust", p.get("trust")) == "high")
    if low * 2 >= n:
        return "weak"
    if high * 10 >= n * 6:
        return "strong"
    return "moderate"
