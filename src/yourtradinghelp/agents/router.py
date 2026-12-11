"""Orchestrator routing rules (spec 6.8.3). Deterministic, so every decision is testable and free.

| Rule | Effect |
| asset class -> specialist | Stocks / FX / Crypto / Commodities (exactly one per brief) |
| news items in the window >= 1 | add News & Sentiment |
| a voter with < 30 OOS trades, Sharpe below the multiple-testing line, or no record;
|   or confidence >= 0.6 | add Backtest Auditor |
| first symbol of the scan for this profile | run Macro & Regime and cache it for the scan |
| a brief cap reached | no LLM agents: template brief marked `budget_limited` |
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from yourtradinghelp.agents.schemas import SPECIALIST_FOR

MIN_OOS_TRADES = 30
BUILT_SPECIALISTS: tuple[str, ...] = ("stocks", "fx", "crypto", "commodities")


@dataclass
class RoutePlan:
    agents: list[
        str
    ]  # fan-out agents in run order (Analyst always first), excluding risk/critic/brief
    specialist: str | None = None
    specialist_missing: bool = False
    budget_limited: bool = False
    run_macro: bool = False
    reasons: list[str] = field(default_factory=list)

    @property
    def all_called(self) -> list[str]:
        return ["orchestrator", *self.agents, "risk", "critic", "brief"]


def weak_voter_evidence(audit: dict[str, Any] | None, min_trades: int = MIN_OOS_TRADES) -> bool:
    """True when any voter has too few OOS trades, sits below the multiple-testing line, or has no record."""
    if not audit or not audit.get("per_strategy"):
        return True
    line = audit.get("multiple_testing_line")
    for p in audit["per_strategy"]:
        if p.get("oos_trades") is None or int(p["oos_trades"]) < min_trades:
            return True
        if (
            line is not None
            and p.get("oos_sharpe") is not None
            and float(p["oos_sharpe"]) < float(line)
        ):
            return True
    return False


def route(
    *,
    asset_class: str,
    confidence: float,
    news_count: int,
    audit: dict[str, Any] | None,
    first_in_scan: bool,
    budget_limited: bool,
    enabled: list[str],
    forced: list[str] | None = None,
) -> RoutePlan:
    """The agents that run for one brief. `forced` is the API's `agents=` override."""
    plan = RoutePlan(agents=[], budget_limited=budget_limited)
    if budget_limited:
        plan.reasons.append("daily or per-scan brief cap reached: template brief, no LLM agents")
        return plan
    chosen = ["analyst"]
    spec = SPECIALIST_FOR.get(asset_class)
    if spec:
        plan.specialist = spec
        if spec in BUILT_SPECIALISTS and spec in enabled:
            chosen.append(spec)
            plan.reasons.append(f"asset class {asset_class}: {spec} specialist")
        else:
            plan.specialist_missing = True
            plan.reasons.append(f"asset class {asset_class}: {spec} specialist not built yet")
    if news_count >= 1 and "news" in enabled:
        chosen.append("news")
        plan.reasons.append(f"{news_count} news items in the window")
    if (weak_voter_evidence(audit) or confidence >= 0.6) and "auditor" in enabled:
        chosen.append("auditor")
        plan.reasons.append("weak voter evidence or confidence >= 0.6")
    if first_in_scan and "macro" in enabled:
        plan.run_macro = True
        chosen.append("macro")
        plan.reasons.append("first symbol of the scan: Macro & Regime, cached for the rest")
    if forced is not None:
        chosen = [
            "analyst",
            *[
                a
                for a in forced
                if a in enabled and a not in ("analyst", "risk", "critic", "brief")
            ],
        ]
        plan.run_macro = "macro" in chosen
        plan.reasons.append("agents overridden by the caller")
    plan.agents = [a for a in dict.fromkeys(chosen) if a == "analyst" or a in enabled]
    return plan
