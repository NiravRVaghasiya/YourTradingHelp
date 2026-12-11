"""Context builder (spec 6.8.4): assembles the facts for one brief with no LLM and gives each
agent only its slice. Slices keep prompts short and make the grounding check tight.

Everything an agent may quote is in its slice, rounded to what a reader sees. Fields that do not
exist yet (VIX, yield curve, credit, breadth, events, fundamentals) are named in `not_available`
instead of being invented.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from yourtradinghelp.agents.schemas import SPECIALISTS
from yourtradinghelp.core.config import RiskCfg
from yourtradinghelp.core.schemas import EnsembleSignal
from yourtradinghelp.ensemble.combiner import counted
from yourtradinghelp.ensemble.regime import SPECS
from yourtradinghelp.features import _math
from yourtradinghelp.features.pipeline import FeatureStore

MACRO_NOT_AVAILABLE = [
    "VIX",
    "VIX3M",
    "term structure",
    "T10Y2Y",
    "credit spread",
    "breadth",
    "dollar proxy",
]
MACRO_SERIES = ["adx14", "choppiness14", "yz_vol_rank_pct", "close_vs_sma50_pct"]


def _r(x: float | None, d: int = 4) -> float | None:
    if x is None or not math.isfinite(float(x)):
        return None
    return round(float(x), d)


@dataclass
class AgentContext:
    symbol: str
    profile_id: str
    scan_id: str
    asset_class: str
    signal: EnsembleSignal
    base: dict[str, Any]  # signal, votes, features, leaderboard, plan, invalidation_level, events
    news: dict[str, Any] | None = None  # news_items + sentiment
    macro: dict[str, Any] | None = None
    audit: dict[str, Any] | None = None
    market: dict[str, Any] | None = None  # market-pack facts for the specialist (agents/market.py)
    extras: dict[str, Any] = field(default_factory=dict)

    def slice(self, agent: str, findings: dict[str, Any] | None = None) -> dict[str, Any]:
        b = self.base
        if agent == "analyst":
            return {k: b[k] for k in ("signal", "votes", "features", "leaderboard")}
        if agent == "news":
            return {"signal": b["signal"], **(self.news or {"news_items": [], "sentiment": {}})}
        if agent == "macro":
            return {"signal": b["signal"], "macro": self.macro or {}}
        if agent in SPECIALISTS:
            return {"signal": b["signal"], "market": self.market or {}, "events": b["events"]}
        if agent == "auditor":
            return {
                "signal": b["signal"],
                "votes": b["votes"],
                "audit": self.audit or {"per_strategy": []},
            }
        full = {**b, "findings": findings or {}}
        if self.news:
            full["sentiment"] = self.news.get("sentiment", {})
            if agent in ("critic", "brief"):
                full["news_items"] = self.news["news_items"]
        if self.market:
            full["market"] = self.market
        if self.macro:
            full["macro"] = self.macro
        if self.audit:
            full["audit"] = self.audit
        if agent == "risk":
            return {
                k: full[k]
                for k in ("signal", "plan", "features", "invalidation_level", "events", "findings")
            }
        return full  # critic and brief see everything


def key_features(bars: pd.DataFrame, atr_n: int = 14) -> dict[str, Any]:
    tail = bars.tail(60)
    close = float(bars["close"].iloc[-1])

    def ret(n: int) -> float | None:
        return None if len(bars) <= n else 100.0 * (close / float(bars["close"].iloc[-1 - n]) - 1.0)

    atr = float(_math.atr_wilder(bars, atr_n)[-1])
    return {
        "close": _r(close), "atr14": _r(atr), "ret_20d_pct": _r(ret(20), 2), "ret_60d_pct": _r(ret(60), 2),
        "high_60": _r(float(tail["high"].max())), "low_60": _r(float(tail["low"].min())),
    }  # fmt: skip


def macro_inputs(
    bars: pd.DataFrame,
    regime: str,
    affinities: dict[str, float],
    market: dict[str, Any] | None = None,
) -> dict[str, Any]:
    f = FeatureStore(bars).frame(SPECS)
    last = f.iloc[-1]
    rank = f["yz.vol"].rolling(252, min_periods=252).rank(pct=True).iloc[-1]
    sma = float(last["sma50.sma"])
    close = float(last["close"])
    inputs = {
        "adx14": _r(last["adx.adx"], 1), "choppiness14": _r(last["chop.chop"], 1),
        "yz_vol_rank_pct": _r(100 * rank, 0) if np.isfinite(rank) else None,
        "close_vs_sma50_pct": _r(100 * (close / sma - 1.0), 1) if np.isfinite(sma) and sma else None,
    }  # fmt: skip
    stress = (
        ["yz_vol_rank_pct"]
        if inputs["yz_vol_rank_pct"] is not None and inputs["yz_vol_rank_pct"] >= 80
        else []
    )
    if market is not None:  # VIX, term structure, T10Y2Y, credit spread, breadth (day 24)
        inputs.update(market["values"])
        if market["values"].get("vix_ratio", 0.0) > 1.0:
            stress.append("vix_ratio")  # backwardation marks market stress (spec 6.2.2)
    return {
        "regime": regime, "inputs": inputs, "affinities": {k: _r(v, 2) for k, v in sorted(affinities.items())},
        "series_ids": list(MACRO_SERIES), "stress": stress,
        "not_available": list(MACRO_NOT_AVAILABLE if market is None else market["missing"]),
    }  # fmt: skip


def _news_block(
    items: list[dict[str, Any]] | None, sentiment: dict[str, Any] | None
) -> dict[str, Any] | None:
    if not items:
        return None
    sc = [float(i["sentiment"]) for i in items]
    sent = {"mean_score": _r(sum(sc) / len(sc), 2), "count": len(items), **(sentiment or {})}
    return {"news_items": items, "sentiment": sent}


def build_context(
    es: EnsembleSignal,
    bars: pd.DataFrame,
    *,
    scan_id: str,
    asset_class: str,
    risk: RiskCfg,
    leaderboard: list[dict[str, Any]] | None = None,
    news_items: list[dict[str, Any]] | None = None,
    sentiment: dict[str, Any] | None = None,
    macro: dict[str, Any] | None = None,
    audit: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
    market: dict[str, Any] | None = None,
) -> AgentContext:
    votes: list[dict[str, Any]] = []
    for v in es.votes:
        votes.append({
            "strategy_key": v.strategy_key, "family": v.family, "action": v.action,
            "confidence": _r(v.confidence, 2), "weight": _r(es.weights.get(v.strategy_key, 0.0), 3),
            "reason": v.reason, "evidence": {k: _r(x, 4) for k, x in v.evidence.items()},
            "counted": counted(v.strategy_key, v.action, v.confidence),
        })  # fmt: skip
    total_w = sum(float(v["weight"] or 0) for v in votes) or 1.0
    opposite = {"BUY": "SELL", "SELL": "BUY"}.get(es.action)
    dis_w = (
        sum(float(v["weight"] or 0) for v in votes if v["counted"] and v["action"] == opposite)
        if opposite
        else sum(float(v["weight"] or 0) for v in votes if v["counted"] and v["action"] != "HOLD")
    )
    n = {
        a: sum(1 for v in votes if v["counted"] and v["action"] == a)
        for a in ("BUY", "SELL", "HOLD")
    }
    feats = key_features(bars)
    plan = None
    inval: float | None = None
    if es.sizing is not None:
        s = es.sizing
        plan = {
            "entry": _r(s.entry_ref, 2), "stop": _r(s.stop, 2), "target": _r(s.target, 2),
            "size_pct": _r(100 * s.size_pct_equity, 2), "risk_pct": _r(100 * s.risk_pct_equity, 2),
            "stop_distance_pct": _r(100 * abs(s.entry_ref - s.stop) / s.entry_ref, 2),
        }  # fmt: skip
        inval = plan["stop"]
    elif es.action in ("BUY", "SELL") and feats["atr14"]:
        sign = 1.0 if es.action == "BUY" else -1.0
        inval = _r(float(feats["close"]) - sign * risk.k_stop * float(feats["atr14"]), 2)
    base = {
        "signal": {
            "symbol": es.symbol, "profile": es.profile_id, "date": es.ts.strftime("%Y-%m-%d"), "action": es.action,
            "score": _r(es.score, 2), "confidence": _r(es.confidence, 2), "regime": es.regime,
            "asset_class": asset_class, "n_total": len(votes), "n_buy": n["BUY"], "n_sell": n["SELL"], "n_hold": n["HOLD"],
            "n_agree": n[es.action], "dissent_weight_pct": _r(100 * dis_w / total_w, 0),
        },
        "votes": votes, "features": feats, "leaderboard": leaderboard or [], "plan": plan,
        "invalidation_level": inval, "events": events or [],
    }  # fmt: skip
    return AgentContext(
        symbol=es.symbol, profile_id=es.profile_id, scan_id=scan_id, asset_class=asset_class, signal=es, base=base,
        news=_news_block(news_items, sentiment),
        macro=macro, audit=audit, market=market,
    )  # fmt: skip
