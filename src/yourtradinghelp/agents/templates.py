"""Template outputs (spec 6.8.6 `demo` provider, 6.8.5 failure handling).

Each function fills an agent's output schema from its context slice with plain rules. They are the
offline answer of the `demo` provider and the replacement for a section that fails the grounding
guard twice. Every number they write is copied from the slice, so they pass the guard themselves.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from yourtradinghelp.agents.checks import critic_verdict, evidence_quality
from yourtradinghelp.agents.llm.types import LLMRequest
from yourtradinghelp.agents.prompts import parse_user


def _f(x: Any, d: int = 2) -> str:
    return f"{float(x):.{d}f}"


def _words(s: str, n: int) -> str:
    w = s.split()
    return s if len(w) <= n else " ".join(w[:n])


def _short(s: str, n: int = 14) -> str:
    return _words(s, n)


def split_votes(ctx: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sig = ctx["signal"]
    votes = [v for v in ctx.get("votes", []) if v.get("counted", True)]  # D168
    if sig["action"] == "HOLD":
        return [v for v in votes if v["action"] == "HOLD"], [
            v for v in votes if v["action"] != "HOLD"
        ]
    opposite = "SELL" if sig["action"] == "BUY" else "BUY"
    return [v for v in votes if v["action"] == sig["action"]], [
        v for v in votes if v["action"] == opposite
    ]


def analyst(ctx: dict[str, Any], feedback: list[str]) -> dict[str, Any]:
    s = ctx["signal"]
    agree, dis = split_votes(ctx)
    agree = sorted(agree, key=lambda v: -float(v.get("weight", 0)))
    dis = sorted(dis, key=lambda v: -float(v.get("weight", 0)))
    t = (
        f"{s['symbol']} is rated {s['action']} (score {_f(s['score'])}, confidence {_f(s['confidence'])}) "
        f"in a {s['regime']} regime. {s['n_agree']} of {s['n_total']} strategies agree."
    )
    if float(s["confidence"]) < 0.5:
        t += " The evidence is thin, so treat this with caution."
    for v in agree[:2]:
        t += f" {v['strategy_key']}: {_short(v['reason'])}."
    if dis:
        t += f" Dissent: {dis[0]['strategy_key']} ({_short(dis[0]['reason'])})."
        if float(s.get("dissent_weight_pct", 0)) > 0:
            t += f" Dissenting votes hold {_f(s['dissent_weight_pct'], 0)}% of the weight."
    return {
        "thesis": _words(t, 115),
        "supporting_votes": [v["strategy_key"] for v in agree],
        "dissenting_votes": [v["strategy_key"] for v in dis],
    }


def news(ctx: dict[str, Any], feedback: list[str]) -> dict[str, Any]:
    items = ctx.get("news_items", [])
    act = ctx["signal"]["action"]
    sc = [float(i["sentiment"]) for i in items]
    if not items:
        return {
            "news_stance": "neutral",
            "key_items": [],
            "sentiment_trend": "no recent news",
            "surprise_flag": False,
        }
    mean = sum(sc) / len(sc)
    sign = {"BUY": 1.0, "SELL": -1.0, "HOLD": 0.0}[act]
    if max(sc) > 0.3 and min(sc) < -0.3:
        stance = "mixed"
    elif sign and mean * sign > 0.15:
        stance = "supports"
    elif sign and mean * sign < -0.15:
        stance = "contradicts"
    else:
        stance = "neutral"
    top = sorted(items, key=lambda i: (-abs(float(i["sentiment"])), i["item_id"]))[:3]
    sent = ctx.get("sentiment", {})
    return {
        "news_stance": stance,
        "key_items": [
            {
                "item_id": i["item_id"],
                "reason": f"{_short(i['title'], 10)} (sentiment {_f(i['sentiment'])})",
            }
            for i in top
        ],
        "sentiment_trend": f"mean sentiment {_f(sent.get('mean_score', mean))} over {sent.get('count', len(items))} items, weekly average {_f(sent.get('ewm_7d', mean))}",
        "surprise_flag": any(abs(x) >= 0.6 for x in sc),
    }


def macro(ctx: dict[str, Any], feedback: list[str]) -> dict[str, Any]:
    m = ctx["macro"]
    i = m["inputs"]
    reg = m["regime"]
    parts = [f"The regime is {reg}."]
    if i.get("adx14") is not None:
        parts.append(
            f"ADX14 is {_f(i['adx14'], 1)} and Choppiness14 is {_f(i['choppiness14'], 1)}."
        )
    if i.get("close_vs_sma50_pct") is not None:
        parts.append(f"Price is {_f(i['close_vs_sma50_pct'], 1)}% from its SMA50.")
    if i.get("yz_vol_rank_pct") is not None:
        parts.append(f"Volatility rank is {_f(i['yz_vol_rank_pct'], 0)}% of its trailing range.")
    if i.get("vix") is not None:
        parts.append(f"VIX is {_f(i['vix'], 1)}.")
    if i.get("vix_ratio") is not None:
        word = "above" if float(i["vix_ratio"]) > 1.0 else "at or below"
        parts.append(f"The VIX to VIX3M ratio is {_f(i['vix_ratio'], 2)}, {word} one.")
    if i.get("t10y2y") is not None:
        parts.append(f"The yield curve spread T10Y2Y is {_f(i['t10y2y'], 2)}.")
    if i.get("credit_spread") is not None:
        parts.append(f"The high-yield credit spread is {_f(i['credit_spread'], 2)}.")
    if i.get("breadth_pct_above_sma200") is not None:
        parts.append(
            f"{_f(i['breadth_pct_above_sma200'], 0)}% of the watchlist is above its SMA200."
        )
    fam = m.get("affinities", {})
    fav = sorted((k for k, v in fam.items() if float(v) >= 1.0), key=lambda k: (-float(fam[k]), k))
    expl = f"In {reg}, " + (
        f"{', '.join(fav)} strategies get more weight."
        if fav
        else "no strategy family is favoured."
    )
    return {
        "backdrop": _words(" ".join(parts), 75),
        "regime_explanation": expl,
        "favoured_families": fav,
        "stress_flags": list(m.get("stress", [])),
    }


def auditor(ctx: dict[str, Any], feedback: list[str]) -> dict[str, Any]:
    per = ctx["audit"]["per_strategy"]
    return {
        "per_strategy": [
            {
                "strategy_key": p["strategy_key"],
                "trust": p["code_trust"],
                "reasons": list(p["reasons"]),
            }
            for p in per
        ],
        "evidence_quality": evidence_quality(per),
    }


def risk(ctx: dict[str, Any], feedback: list[str]) -> dict[str, Any]:
    s, p, f = ctx["signal"], ctx.get("plan"), ctx.get("findings", {})
    risks: list[str] = []
    if s["regime"] == "HIGH_VOL":
        risks.append("The regime is HIGH_VOL: position sizes are halved and moves can be sudden.")
    elif s["regime"] == "RANGE" and s["action"] != "HOLD":
        risks.append("The regime is RANGE: trend signals tend to whipsaw.")
    if float(s.get("dissent_weight_pct", 0)) >= 30:
        risks.append(f"Dissenting strategies hold {_f(s['dissent_weight_pct'], 0)}% of the weight.")
    if p:
        risks.append(
            f"The stop is {_f(p['stop_distance_pct'])}% from entry, so a gap through {_f(p['stop'])} costs more than planned."
        )
    n = f.get("news")
    if n and n.get("news_stance") == "contradicts":
        risks.append("Recent news contradicts the signal.")
    a = f.get("auditor")
    if a and a.get("evidence_quality") == "weak":
        risks.append("Backtest evidence is weak for the voting strategies.")
    m = f.get("macro")
    if m and m.get("stress_flags"):
        risks.append("Stress flags: " + ", ".join(m["stress_flags"]) + ".")
    for ev in ctx.get("events", []):
        risks.append(f"Event {ev['event_id']} is {ev['trading_days_away']} trading days away.")
    if not risks:
        risks.append("No special risk flag beyond normal market risk.")
    inv = ctx.get("invalidation_level")
    comment = (
        f"Planned size is {_f(p['size_pct'])}% of equity risking {_f(p['risk_pct'])}%."
        if p
        else "No position plan: the signal is shown but not sized."
    )
    return {"risks": risks, "invalidation_level": inv, "position_comment": comment}


def critic(ctx: dict[str, Any], feedback: list[str]) -> dict[str, Any]:
    verdict, issues, target = critic_verdict(ctx)
    return {"verdict": verdict, "issues": issues, "revise_target": target}


def brief(ctx: dict[str, Any], feedback: list[str]) -> dict[str, Any]:
    s, f = ctx["signal"], ctx.get("findings", {})
    an, rk, nw, mc, au = (f.get(k) for k in ("analyst", "risk", "news", "macro", "auditor"))
    weak = float(s["confidence"]) < 0.4
    q = (au or {}).get("evidence_quality", "weak")
    head = f"{s['symbol']}: {s['action']} signal, confidence {_f(s['confidence'])}"
    if weak:
        head += " (weak signal)"
    summary = _words((an or {}).get("thesis", head), 90)
    if q == "weak":
        summary += " Backtest evidence is weak."
    elif q == "moderate":
        summary += " Backtest evidence is moderate."
    bear = list((rk or {}).get("risks", []))
    if nw and nw.get("news_stance") == "contradicts" and not any("news" in b.lower() for b in bear):
        bear.append("The news contradicts the signal.")
    if not bear:
        bear = ["No specific bear-case item was raised."]
    inv = (rk or {}).get("invalidation_level")
    change = (
        f"A close beyond {_f(inv)} would invalidate the signal. " if inv is not None else ""
    ) + "The signal also changes if the majority of strategies flip their vote."
    pos = (an or {}).get("supporting_votes", [])
    mv = next(
        (f[k]["market_view"] for k in ("stocks", "fx", "crypto", "commodities") if f.get(k)), None
    )
    bull = f"{s['n_agree']} of {s['n_total']} strategies agree" + (
        f": {', '.join(pos[:4])}." if pos else "."
    )
    return {
        "headline": head,
        "summary": summary,
        "bull_case": bull,
        "bear_case": " ".join(bear),
        "market_view": mv,
        "news_summary": None
        if not nw
        else f"News stance: {nw['news_stance']}. {nw['sentiment_trend']}.",
        "macro_backdrop": None if not mc else mc["backdrop"],
        "evidence_quality": q,
        "what_would_change_my_mind": change,
    }


def _factors(ac: str, v: dict[str, float]) -> list[tuple[int, str]]:
    """(direction the fact points to for the base asset: +1 up, -1 down, 0 neutral, sentence)."""
    out: list[tuple[int, str]] = []

    def has(k: str) -> bool:
        return k in v

    if ac in ("equity", "etf_index") and has("rs_sector.mansfield"):
        m = v["rs_sector.mansfield"]
        out.append(
            (
                1 if m > 0 else -1,
                f"Relative strength against the benchmark is {_f(m, 3)} (Mansfield)",
            )
        )
    if ac == "equity":
        if has("earnings_effect.days_since") and has("earnings_effect.gap_atr") and v["earnings_effect.days_since"] <= 20 and abs(v["earnings_effect.gap_atr"]) > 1.5:  # fmt: skip
            g = v["earnings_effect.gap_atr"]
            out.append((1 if g > 0 else -1, f"Earnings gap of {_f(g)} ATR {_f(v['earnings_effect.days_since'], 0)} bars ago: post-earnings drift"))  # fmt: skip
        if has("short_interest.days_to_cover") and v["short_interest.days_to_cover"] >= 5:
            out.append((1, f"Days to cover is {_f(v['short_interest.days_to_cover'], 1)}: crowded shorts, squeeze risk"))  # fmt: skip
        if has("insider_buying.buy_count") and v["insider_buying.buy_count"] >= 2:
            out.append((1, f"{_f(v['insider_buying.buy_count'], 0)} insider purchases filed recently"))  # fmt: skip
    if ac == "etf_index":
        if has("pct_above_sma.above200"):
            p = v["pct_above_sma.above200"]
            out.append((1 if p >= 50 else -1, f"{_f(p, 0)}% of the universe is above its long-term average"))  # fmt: skip
        if has("mcclellan.oscillator"):
            o = v["mcclellan.oscillator"]
            out.append((1 if o > 0 else -1, f"McClellan oscillator is {_f(o, 1)}"))
        if has("vix_term.backwardation") and v["vix_term.backwardation"] > 0:
            out.append((-1, f"VIX is above VIX3M (ratio {_f(v.get('vix_term.vix_vix3m', 0))}): stress"))  # fmt: skip
    if ac == "fx":
        if has("carry.diff"):
            out.append((1 if v["carry.diff"] > 0 else -1, f"Rate differential is {_f(v['carry.diff'])} points at percentile {_f(v.get('carry.pct', 0))}"))  # fmt: skip
        if has("currency_strength.diff"):
            d = v["currency_strength.diff"]
            out.append((1 if d > 0 else -1, f"Currency strength gap, base minus quote, is {_f(d, 4)}"))  # fmt: skip
        if has("cot.comm_pct") and (v["cot.comm_pct"] >= 0.9 or v["cot.comm_pct"] <= 0.1):
            out.append((1 if v["cot.comm_pct"] >= 0.9 else -1, f"Commercials' net position sits at percentile {_f(v['cot.comm_pct'])} of three years"))  # fmt: skip
        if has("round_levels.dist_pips") and abs(v["round_levels.dist_pips"]) <= 5:
            out.append(
                (0, f"Price is {_f(v['round_levels.dist_pips'], 1)} pips from a round level")
            )
    if ac == "crypto":
        if has("funding.pct90") and (v["funding.pct90"] >= 0.95 or v["funding.pct90"] <= 0.05):
            out.append((-1 if v["funding.pct90"] >= 0.95 else 1, f"Funding sits at percentile {_f(v['funding.pct90'])} of its recent range: crowded {'longs' if v['funding.pct90'] >= 0.95 else 'shorts'}"))  # fmt: skip
        if has("open_interest.oi_chg"):
            c = v["open_interest.oi_chg"]
            out.append((0, f"Open interest changed {_f(c, 3)} over the last observations"))
        if has("basis.basis_pct") and v["basis.basis_pct"] > 1.0:
            out.append((-1, f"Futures basis is {_f(v['basis.basis_pct'])}% over spot: demand for leverage"))  # fmt: skip
    if ac == "commodity":
        if has("term_structure.roll_yield"):
            r = v["term_structure.roll_yield"]
            out.append((1 if r > 0 else -1, f"Roll yield is {_f(r)}: {'backwardation' if r > 0 else 'contango'}"))  # fmt: skip
        if has("cot.comm_pct") and (v["cot.comm_pct"] >= 0.9 or v["cot.comm_pct"] <= 0.1):
            out.append((1 if v["cot.comm_pct"] >= 0.9 else -1, f"Commercials' net position sits at percentile {_f(v['cot.comm_pct'])} of three years"))  # fmt: skip
        if has("eia_inventory.z") and abs(v["eia_inventory.z"]) >= 1:
            z = v["eia_inventory.z"]
            out.append((-1 if z > 0 else 1, f"Crude inventories are {_f(z, 1)} standard deviations from the five-year norm"))  # fmt: skip
    return out


def _cost_note(ac: str, c: dict[str, Any]) -> str:
    if ac == "fx" and "swap_long" in c:
        return f"Swap per night: long {_f(c['swap_long'], 2)}, short {_f(c.get('swap_short', 0), 2)} pips; spread {_f(c.get('spread', 0), 5)}."  # fmt: skip
    if ac == "commodity" and "financing" in c:
        return (
            f"CFD financing is {_f(c['financing'], 3)} a year; spread {_f(c.get('spread', 0), 2)}."
        )
    if ac == "crypto" and "funding_last" in c:
        return f"Last funding rate {_f(c['funding_last'], 5)} per funding period; spread {_f(c.get('spread', 0), 2)}."  # fmt: skip
    if "spread" in c:
        return f"Spread {_f(c['spread'], 4)} per unit."
    return "No holding-cost data is stored for this instrument."


def specialist(ctx: dict[str, Any], feedback: list[str]) -> dict[str, Any]:
    """Market specialist template (Stocks, FX, Crypto, Commodities): rules, not opinions."""
    m = ctx.get("market") or {}
    sig = ctx["signal"]
    ac = str(m.get("asset_class", ""))
    sign = {"BUY": 1, "SELL": -1, "HOLD": 0}[sig["action"]]
    fac = _factors(ac, m.get("values", {}))
    conf = [t for d, t in fac if sign and d == sign]
    conf_ = [t for d, t in fac if sign and d == -sign]
    head = f"{sig['symbol']}: market pack read."
    gaps = m.get("not_available", [])
    view = head + (" Some inputs have no data." if gaps else "")
    if fac:
        view += " " + ". ".join(t for _, t in fac[:3]) + "."
    return {
        "market_view": _words(view, 60),
        "confirming_factors": [_words(t, 25) for t in conf],
        "conflicting_factors": [_words(t, 25) for t in conf_],
        "event_risk": [
            {
                "event_id": e["event_id"],
                "date": e["date"],
                "note": f"{e['trading_days_away']} trading days away",
            }  # fmt: skip
            for e in m.get("schedule", [])
        ],
        "holding_cost_note": _cost_note(ac, m.get("holding_cost", {})),
    }


TEMPLATES: dict[str, Callable[[dict[str, Any], list[str]], dict[str, Any]]] = {
    "analyst": analyst, "news": news, "macro": macro, "auditor": auditor, "risk": risk,
    "critic": critic, "brief": brief,
    "stocks": specialist, "fx": specialist, "crypto": specialist, "commodities": specialist,
}  # fmt: skip


def template_output(
    agent: str, ctx: dict[str, Any], feedback: list[str] | None = None
) -> dict[str, Any]:
    return TEMPLATES[agent](ctx, feedback or [])


def respond(req: LLMRequest) -> dict[str, Any]:
    """The `demo` provider's answer: parse the prompt and fill the agent's template."""
    agent, ctx, feedback = parse_user(req.user)
    if agent == "probe":
        return {"ok": True}
    return template_output(agent, ctx, feedback)
