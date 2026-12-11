"""Structured outputs of the agents (spec 6.8.4). Agents never create, change or size signals."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Trust = Literal["high", "medium", "low"]
Quality = Literal["strong", "moderate", "weak"]
AGENT_NAMES = (
    "orchestrator", "analyst", "risk", "critic", "brief", "news", "macro", "auditor",
    "stocks", "fx", "crypto", "commodities",
)  # fmt: skip
SPECIALISTS = ("stocks", "fx", "crypto", "commodities")
LLM_AGENTS = ("analyst", "risk", "critic", "brief", "news", "macro", "auditor", *SPECIALISTS)
SPECIALIST_FOR = {
    "equity": "stocks", "etf_index": "stocks", "fx": "fx", "crypto": "crypto", "commodity": "commodities",
}  # fmt: skip


class _Out(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AnalystOut(_Out):
    thesis: str  # at most 120 words
    supporting_votes: list[str]
    dissenting_votes: list[str]


class NewsKeyItem(_Out):
    item_id: str
    reason: str


class NewsOut(_Out):
    news_stance: Literal["supports", "contradicts", "neutral", "mixed"]
    key_items: list[NewsKeyItem]
    sentiment_trend: str
    surprise_flag: bool


class MacroOut(_Out):
    backdrop: str  # at most 80 words
    regime_explanation: str
    favoured_families: list[str]
    stress_flags: list[str]  # series IDs from the context slice


class EventRisk(_Out):
    event_id: str  # an id from the market slice schedule
    date: str
    note: str


class SpecialistOut(_Out):
    """Market specialist (spec 6.8.4): one shape for Stocks, FX, Crypto and Commodities."""

    market_view: str  # at most 60 words
    confirming_factors: list[str]
    conflicting_factors: list[str]
    event_risk: list[EventRisk]
    holding_cost_note: str


class AuditStrategy(_Out):
    strategy_key: str
    trust: Trust
    reasons: list[str]


class AuditorOut(_Out):
    per_strategy: list[AuditStrategy]
    evidence_quality: Quality


class RiskOut(_Out):
    risks: list[str]
    invalidation_level: float | None
    position_comment: str


class CriticOut(_Out):
    verdict: Literal["pass", "revise", "weak_signal"]
    issues: list[str]
    revise_target: str | None = None


class BriefOut(_Out):
    headline: str
    summary: str
    # the case FOR the signal's action and the case AGAINST it, whatever the direction (D168):
    # for a SELL the "bull" field holds the bearish evidence; names kept for stored briefs
    bull_case: str = Field(description="the case for the signal's action")
    bear_case: str = Field(description="the case against the signal's action")
    market_view: str | None = None
    news_summary: str | None = None
    macro_backdrop: str | None = None
    evidence_quality: Quality
    what_would_change_my_mind: str


class AgentBrief(BriefOut):
    """The final brief (spec 6.8.4): the Brief agent's fields plus what the graph adds."""

    agents_called: list[str] = Field(default_factory=list)
    grounding_score: float = 1.0


OUTPUT_MODELS: dict[str, type[_Out]] = {
    "analyst": AnalystOut, "news": NewsOut, "macro": MacroOut, "auditor": AuditorOut,
    "risk": RiskOut, "critic": CriticOut, "brief": BriefOut,
    **{s: SpecialistOut for s in SPECIALISTS},
}  # fmt: skip
