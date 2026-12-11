"""Deterministic eval cases (seeded). They are synthetic: they exercise the pipeline and the
guard, they do not measure how well a real model reads real markets."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from yourtradinghelp.agents.audit import judge_checks
from yourtradinghelp.agents.context import AgentContext, build_context
from yourtradinghelp.core.config import RiskCfg
from yourtradinghelp.core.schemas import EnsembleSignal, PositionPlan, Signal
from yourtradinghelp.data.news.synthetic import NEG, NEU, POS
from yourtradinghelp.data.sentiment.finbert import LexiconScorer

ASSETS = ["equity", "fx", "crypto", "commodity"]
KEYS = [("sma_cross@20_50", "trend"), ("macd_cross@12_26_9", "trend"), ("donchian@20", "trend"), ("rsi_extreme@14_30_70", "meanrev"),
        ("bollinger_bounce@20_2", "meanrev"), ("roc@20", "momentum"), ("atr_breakout@14_2", "volatility"), ("zscore_revert@20", "meanrev")]  # fmt: skip


def _bars(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 130)))
    hi, lo = (
        close * (1 + np.abs(rng.normal(0, 0.004, 130))),
        close * (1 - np.abs(rng.normal(0, 0.004, 130))),
    )
    idx = pd.date_range("2023-10-02", periods=130, freq="B", tz="UTC")
    return pd.DataFrame(
        {"open": close, "high": hi, "low": lo, "close": close, "volume": 1e6}, index=idx
    )


@dataclass
class BriefCase:
    ctx: AgentContext
    asset_class: str
    kind: str  # strong | weak | conflicting
    dissent_heavy: bool
    event: bool
    news_contradicts: bool


def audit_for(rng: np.random.Generator, voters: list[str], weak: bool) -> dict[str, Any]:
    per = []
    for k in voters:
        trades = int(rng.integers(5, 29)) if weak else int(rng.integers(40, 120))
        sh = float(np.round(rng.uniform(-0.2, 0.3) if weak else rng.uniform(0.8, 1.6), 2))
        checks, reasons, trust = judge_checks(
            oos_trades=trades, oos_sharpe=sh, line=0.6, trials=len(voters), sharpe_2x=sh * 0.7, recent=sh, full=sh, regime_share=55.0,
        )  # fmt: skip
        per.append({"strategy_key": k, "oos_trades": trades, "oos_sharpe": sh, "sharpe_2x_cost": round(sh * 0.7, 2), "recent_sharpe": sh,
                    "full_sharpe": sh, "regime_top_share_pct": 55.0, "checks": checks, "reasons": reasons, "code_trust": trust})  # fmt: skip
    return {"per_strategy": per, "multiple_testing_line": 0.6, "trials": len(voters), "min_trades": 30, "cost_multiplier": 2, "recency_months": 12,
            "regime_share_limit_pct": 80, "not_computed": ["Deflated Sharpe", "PBO", "parameter stability"]}  # fmt: skip


def brief_cases(n: int = 60, seed: int = 7) -> list[BriefCase]:
    rng = np.random.default_rng(seed)
    scorer = LexiconScorer()
    out: list[BriefCase] = []
    for i in range(n):
        kind = ("strong", "weak", "conflicting")[i % 3]
        asset = ASSETS[i % 4]
        action = (
            ("BUY", "SELL", "BUY", "HOLD")[int(rng.integers(0, 4))]
            if kind != "weak"
            else ("HOLD", "BUY")[i % 2]
        )
        conf = {"strong": 0.72, "weak": 0.28, "conflicting": 0.5}[kind] + float(
            np.round(rng.uniform(-0.04, 0.04), 2)
        )
        regime = ("TREND_UP", "TREND_DOWN", "RANGE", "HIGH_VOL")[int(rng.integers(0, 4))]
        ts = datetime(2024, 3, 1, 21, tzinfo=UTC) + timedelta(days=i)
        votes, weights = [], {}
        for j, (k, fam) in enumerate(KEYS[: 5 + int(rng.integers(0, 4))]):
            if kind == "conflicting":
                act = ("BUY", "SELL")[j % 2]
            elif action == "HOLD":
                act = "HOLD" if j % 3 else ("BUY", "SELL")[j % 2]
            else:
                act = action if j % 4 else ("SELL" if action == "BUY" else "BUY")
            a = float(np.round(rng.uniform(95, 105), 2))
            votes.append(Signal(symbol=f"S{i}", ts=ts, timeframe="1d", profile_id="eval", strategy_key=k, family=fam, action=act,
                                confidence=float(np.round(rng.uniform(0.4, 0.9), 2)), reason=f"close {a:.2f} vs level {a * 0.97:.2f}", evidence={"close": a}))  # fmt: skip
            weights[k] = float(np.round(rng.uniform(0.05, 0.3), 3))
        tot = sum(weights.values())
        weights = {k: round(v / tot, 3) for k, v in weights.items()}
        close = float(_bars(i)["close"].iloc[-1])
        plan = PositionPlan(entry_ref=round(close, 2), stop=round(close * 0.94, 2), target=round(close * 1.09, 2), size_pct_equity=0.08, risk_pct_equity=0.0048) if (action != "HOLD" and conf >= 0.3) else None  # fmt: skip
        es = EnsembleSignal(symbol=f"S{i}", ts=ts, timeframe="1d", profile_id="eval", action=action, score=0.3 if action == "BUY" else -0.3 if action == "SELL" else 0.0,
                            confidence=conf, regime=regime, votes=votes, weights=weights, sizing=plan)  # fmt: skip
        contra = i % 5 == 0 and action in ("BUY", "SELL")
        news = None
        if i % 4 != 3:
            pool = (
                (NEG if action == "BUY" else POS)
                if contra
                else (POS if action == "BUY" else NEG if action == "SELL" else NEU)
            )
            titles = [pool[(i + j) % 3].format(s=f"S{i}") for j in range(1 + i % 3)]
            news = [{"item_id": f"n{i}x{j}", "title": t, "published": "2024-02-28", "sentiment": s, "move_since_pct": float(np.round(rng.uniform(-3, 3), 2))}
                    for j, (t, s) in enumerate(zip(titles, scorer.score(titles), strict=True))]  # fmt: skip
        event = i % 6 == 0
        events = (
            [
                {
                    "event_id": f"event-{i}",
                    "type": "earnings",
                    "date": "2024-03-04",
                    "trading_days_away": 2,
                }
            ]
            if event
            else []
        )
        regime_in = {"regime": regime, "inputs": {"adx14": 27.0, "choppiness14": 40.0, "yz_vol_rank_pct": 90 if regime == "HIGH_VOL" else 40, "close_vs_sma50_pct": 2.5},
                     "affinities": {"trend": 1.2, "meanrev": 0.7}, "series_ids": ["adx14", "choppiness14", "yz_vol_rank_pct", "close_vs_sma50_pct"],
                     "stress": ["yz_vol_rank_pct"] if regime == "HIGH_VOL" else [], "not_available": ["VIX"]}  # fmt: skip
        ctx = build_context(es, _bars(i), scan_id=f"evalscan{i}", asset_class=asset, risk=RiskCfg(), news_items=news,
                            macro=regime_in, audit=audit_for(rng, [v.strategy_key for v in votes], weak=i % 2 == 0), events=events,
                            market=market_for(asset, i))  # fmt: skip
        out.append(
            BriefCase(
                ctx,
                asset,
                kind,
                float(ctx.base["signal"]["dissent_weight_pct"]) >= 30,
                event,
                contra,
            )
        )
    return out


# ---- Orchestrator: 50 routing cases ------------------------------------------------------------------
def routing_cases() -> list[dict[str, Any]]:
    """(inputs, expected agent set). The expectation is written out from spec 6.8.3, independent of `route`."""
    cases: list[dict[str, Any]] = []
    for asset in ("equity", "etf_index", "fx", "crypto", "commodity"):
        for news in (0, 3):
            for weak in (False, True):
                for conf in (0.5, 0.7):
                    for first in (False, True):
                        if len(cases) >= 50 and not (asset == "equity" and conf == 0.7):
                            continue
                        exp = {"analyst"}
                        if news >= 1:
                            exp.add("news")
                        if weak or conf >= 0.6:
                            exp.add("auditor")
                        if first:
                            exp.add("macro")
                        cases.append(
                            {
                                "asset_class": asset,
                                "news": news,
                                "weak": weak,
                                "confidence": conf,
                                "first": first,
                                "expected": exp,
                            }
                        )
    return cases[:50]


# ---- News & Sentiment: 150 labelled pairs ------------------------------------------------------------------
def news_pairs(n: int = 150) -> list[dict[str, Any]]:
    scorer = LexiconScorer()
    pairs: list[dict[str, Any]] = []
    pools = {"pos": POS, "neg": NEG, "neu": NEU}
    syms = ["NVDA", "AAPL", "MSFT", "SPY", "BTC", "EURUSD", "GLD", "XOM"]
    i = 0
    while len(pairs) < n:
        action = ("BUY", "SELL", "HOLD")[i % 3]
        pol = ("pos", "neg", "neu")[(i // 3) % 3]
        title = pools[pol][(i // 9) % 3].format(s=syms[i % len(syms)])
        label = (
            "neutral"
            if pol == "neu" or action == "HOLD"
            else ("supports" if (pol == "pos") == (action == "BUY") else "contradicts")
        )
        pairs.append(
            {
                "action": action,
                "title": title,
                "sentiment": scorer.score([title])[0],
                "label": label,
            }
        )
        i += 1
    return pairs


# ---- Macro & Regime: 20 snapshots (illustrative inputs, not market data) -------------------------------------------
def macro_snapshots() -> list[dict[str, Any]]:
    rows = [("March 2020 crash", "HIGH_VOL", 97, 55.0, -18.0), ("2022 rate-hike slide", "TREND_DOWN", 85, 33.0, -6.5), ("2021 calm uptrend", "TREND_UP", 30, 31.0, 5.0),
            ("2017 low-vol grind", "TREND_UP", 8, 29.0, 3.2), ("2018 Q4 sell-off", "HIGH_VOL", 92, 40.0, -9.0), ("2015 August flash", "HIGH_VOL", 99, 22.0, -7.0)]  # fmt: skip
    out = []
    for i in range(20):
        name, reg, rank, adx, gap = rows[i % len(rows)]
        out.append(
            {
                "name": f"{name} #{i}",
                "regime": reg,
                "yz_vol_rank_pct": rank - i % 3,
                "adx14": adx,
                "gap": gap,
                "expected_stress": rank - i % 3 >= 80,
            }
        )
    return out


# ---- Backtest Auditor: 20 seeded weak and 10 sound ------------------------------------------------------------------
def auditor_cases() -> list[dict[str, Any]]:
    weak_kinds = [
        dict(
            oos_trades=12,
            oos_sharpe=1.2,
            line=0.6,
            sharpe_2x=0.8,
            recent=1.0,
            full=1.0,
            regime_share=50.0,
        ),  # few trades
        dict(
            oos_trades=60,
            oos_sharpe=0.2,
            line=0.9,
            sharpe_2x=0.1,
            recent=0.2,
            full=0.2,
            regime_share=50.0,
        ),  # below the line
        dict(
            oos_trades=60,
            oos_sharpe=1.1,
            line=0.6,
            sharpe_2x=-0.3,
            recent=1.0,
            full=1.1,
            regime_share=50.0,
        ),  # cost fragile
        dict(
            oos_trades=60,
            oos_sharpe=1.1,
            line=0.6,
            sharpe_2x=0.6,
            recent=1.0,
            full=1.1,
            regime_share=93.0,
        ),  # one regime
        dict(
            oos_trades=60,
            oos_sharpe=0.9,
            line=0.6,
            sharpe_2x=0.6,
            recent=-0.5,
            full=0.9,
            regime_share=50.0,
        ),  # recency
    ]
    weak = [
        {**weak_kinds[i % 5], "oos_trades": weak_kinds[i % 5]["oos_trades"] + (i // 5)}
        for i in range(20)
    ]
    sound = [
        dict(
            oos_trades=50 + 5 * i,
            oos_sharpe=1.0 + 0.05 * i,
            line=0.6,
            trials=11,
            sharpe_2x=0.7,
            recent=0.9,
            full=1.0,
            regime_share=55.0,
        )
        for i in range(10)
    ]
    out = []
    for kw in weak:
        out.append({"weak": True, "numbers": {"trials": 11, **kw}})
    for kw in sound:
        out.append({"weak": False, "numbers": kw})
    return out


# ---- Market specialists: 15 cases per market (spec 11.5) -------------------------------------------------------
SPECIALIST_OF = {"equity": "stocks", "fx": "fx", "crypto": "crypto", "commodity": "commodities"}


def _cost(asset: str) -> dict[str, float]:
    return {
        "equity": {"spread": 0.01},
        "fx": {"spread": 0.0001, "swap_long": -0.5, "swap_short": 0.2},
        "crypto": {"spread": 1.0, "funding_last": 0.0003},
        "commodity": {"spread": 0.3, "financing": 0.05},
    }[asset]


def specialist_cases(seed: int = 11) -> list[dict[str, Any]]:
    """Each case has one key factor the specialist must mention (`keyword`, lower case), e.g.
    earnings in 2 days, negative carry, extreme funding, steep contango. Synthetic values."""
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    kinds = {
        "equity": [
            ("earnings_soon", "earnings"), ("squeeze", "squeeze"), ("drift", "drift"),
            ("insider", "insider"), ("weak_rs", "relative strength"),
        ],
        "fx": [
            ("neg_carry", "differential"), ("pos_carry", "differential"), ("cot_long", "commercials"),
            ("cot_short", "commercials"), ("round", "round level"),
        ],
        "crypto": [
            ("fund_high", "funding"), ("fund_low", "funding"), ("basis", "basis"),
            ("oi", "open interest"), ("fund_high2", "crowded"),
        ],
        "commodity": [
            ("contango", "contango"), ("backwardation", "backwardation"), ("cot_c", "commercials"),
            ("eia", "inventories"), ("contango2", "roll yield"),
        ],
    }  # fmt: skip
    for asset, ks in kinds.items():
        for i in range(15):
            kind, kw = ks[i % len(ks)]

            def r(a: float, b: float) -> float:
                return float(np.round(rng.uniform(a, b), 2))

            v: dict[str, float] = {}
            sched: list[dict[str, Any]] = []
            if kind == "earnings_soon":
                sched = [
                    {
                        "event_id": f"earnings:S{i}:2024-03-0{4 + i % 3}",
                        "date": f"2024-03-0{4 + i % 3}",
                        "trading_days_away": 1 + i % 3,
                    }
                ]
            elif kind == "squeeze":
                v["short_interest.days_to_cover"] = r(5.5, 12)
            elif kind == "drift":
                v |= {
                    "earnings_effect.days_since": float(i % 10),
                    "earnings_effect.gap_atr": r(1.8, 4),
                }
            elif kind == "insider":
                v["insider_buying.buy_count"] = float(2 + i % 4)
            elif kind == "weak_rs":
                v["rs_sector.mansfield"] = r(-0.3, -0.05)
            elif kind in ("neg_carry", "pos_carry"):
                v |= {
                    "carry.diff": r(-3, -0.6) if kind == "neg_carry" else r(0.6, 3),
                    "carry.pct": r(0, 1),
                }
            elif kind in ("cot_long", "cot_c"):
                v["cot.comm_pct"] = r(0.91, 1.0)
            elif kind == "cot_short":
                v["cot.comm_pct"] = r(0.0, 0.09)
            elif kind == "round":
                v["round_levels.dist_pips"] = r(-4.5, 4.5)
            elif kind in ("fund_high", "fund_high2"):
                v["funding.pct90"] = r(0.96, 1.0)
            elif kind == "fund_low":
                v["funding.pct90"] = r(0.0, 0.04)
            elif kind == "basis":
                v["basis.basis_pct"] = r(1.5, 6)
            elif kind == "oi":
                v["open_interest.oi_chg"] = r(0.05, 0.3)
            elif kind in ("contango", "contango2"):
                v["term_structure.roll_yield"] = r(-0.4, -0.05)
            elif kind == "backwardation":
                v["term_structure.roll_yield"] = r(0.05, 0.4)
            elif kind == "eia":
                v["eia_inventory.z"] = r(1.2, 3) * (1 if i % 2 else -1)
            action = ("BUY", "SELL")[i % 2]
            out.append({
                "agent": SPECIALIST_OF[asset], "kind": kind, "keyword": kw,
                "ctx": {
                    "signal": {"symbol": f"S{i}", "action": action, "confidence": 0.6},
                    "market": {"asset_class": asset, "values": v, "holding_cost": _cost(asset), "schedule": sched, "not_available": []},
                    "events": [{"event_id": e["event_id"], "trading_days_away": e["trading_days_away"]} for e in sched],
                },
            })  # fmt: skip
    return out


def market_for(asset: str, i: int) -> dict[str, Any]:
    """A plain market slice for whole-brief cases (one factor, no events)."""
    c = [x for x in specialist_cases() if x["ctx"]["market"]["asset_class"] == asset]
    m = dict(c[i % len(c)]["ctx"]["market"])
    m["schedule"] = []
    return m
