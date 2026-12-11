"""Market-pack facts for the specialist agents (spec 6.8.4 "Market specialist"): the last value of
each market-pack indicator, the instrument's holding costs and the dated events, with no LLM.

`values` keys are `<indicator>.<output>`; an indicator with no value is named in `not_available`
instead of being invented. `schedule` lists dated events with ids the specialist may cite
(earnings date, the next COT release, the next funding time); only earnings go to the
Critic/Brief hard rule on events within 3 trading days (`events`), because a weekly COT release or
an 8-hour funding time would otherwise force a mention in every brief.
Facts only: which way a value points is the specialist template's rule, not this module's.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from yourtradinghelp.features._ctx import get_series
from yourtradinghelp.features.base import IndicatorContext, feature
from yourtradinghelp.features.pipeline import FeatureStore

PLAN: dict[str, list[tuple[str, dict[str, Any], list[str]]]] = {
    "equity": [
        ("rs_sector", {}, ["mansfield", "rs_ret"]),
        ("earnings_effect", {}, ["days_since", "gap_atr", "rvol", "days_to_next"]),
        ("short_interest", {}, ["days_to_cover"]),
        ("insider_buying", {}, ["buy_count", "buy_value"]),
    ],
    "etf_index": [
        ("rs_sector", {}, ["mansfield"]),
        ("pct_above_sma", {}, ["above50", "above200"]),
        ("mcclellan", {}, ["oscillator"]),
        ("new_highs_lows", {}, ["net_pct"]),
        ("sector_rotation", {}, ["rs_top", "rs_bottom", "n_sectors"]),
        ("vix_term", {}, ["vix_vix3m", "backwardation"]),
    ],
    "fx": [
        ("currency_strength", {}, ["base", "quote", "diff"]),
        ("carry", {}, ["diff", "pct"]),
        ("dollar_index", {}, ["corr"]),
        ("cot", {}, ["comm_pct", "noncomm_pct"]),
        ("round_levels", {}, ["dist_pips"]),
    ],
    "crypto": [
        ("funding", {}, ["rate", "pct90"]),
        ("open_interest", {}, ["oi_chg"]),
        ("basis", {}, ["basis_pct"]),
        ("long_short_ratio", {}, ["ratio"]),
        ("weekend_vol", {}, ["ratio"]),
    ],
    "commodity": [
        ("term_structure", {}, ["roll_yield", "contango"]),
        ("cot", {}, ["comm_pct", "noncomm_pct"]),
        ("seasonality", {}, ["moy_avg"]),
        ("eia_inventory", {}, ["z", "vs_5y"]),
        ("metal_ratios", {}, ["gold_silver", "copper_gold"]),
    ],
}


def _r(x: float, d: int = 4) -> float | None:
    return round(float(x), d) if x is not None and math.isfinite(float(x)) else None


def _busdays(a: datetime, b: datetime) -> int:
    return int(np.busday_count(a.date(), b.date()))


def market_slice(
    asset_class: str,
    symbol: str,
    bars: pd.DataFrame,
    ictx: IndicatorContext,
    instrument: dict[str, Any] | None,
    now: datetime,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """`(market slice, events)`. `instrument` holds the instruments-table fields of the symbol."""
    store = FeatureStore(bars, ictx)
    values: dict[str, float] = {}
    missing: list[str] = []
    for ind, params, outs in PLAN.get(asset_class, []):
        try:
            row = store.get(feature(ind, **params)).iloc[-1]
        except Exception:  # an indicator that cannot run here is a gap, not a crash
            missing += [f"{ind}.{o}" for o in outs]
            continue
        for o in outs:
            v = _r(row[o])
            if v is None:
                missing.append(f"{ind}.{o}")
            else:
                values[f"{ind}.{o}"] = v
    inst = instrument or {}
    cost: dict[str, float] = {}
    for k in ("spread", "swap_long", "swap_short", "financing"):
        v = inst.get(k)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            cost[k] = _r(v, 6) or 0.0
    now = now if now.tzinfo else now.replace(tzinfo=UTC)
    schedule: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    close = bars["close_ts"].iloc[-1].to_pydatetime()
    ev = get_series(ictx, "EVENT:earnings")
    if ev is not None:
        ts = pd.to_datetime(ev["ts"], utc=True)
        av = pd.to_datetime(ev["available_from"], utc=True)
        nxt = ts[(ts > close) & (av <= close)]
        if len(nxt):
            t = nxt.min().to_pydatetime()
            e = {
                "event_id": f"earnings:{symbol}:{t.date()}",
                "date": str(t.date()),
                "trading_days_away": _busdays(close, t),
            }
            schedule.append(e)
            events.append({"event_id": e["event_id"], "trading_days_away": e["trading_days_away"]})
    if asset_class in ("fx", "commodity"):
        d = close.date()
        fri = d + timedelta(days=(4 - d.weekday()) % 7 or 7)
        schedule.append({"event_id": f"cot_release:{fri}", "date": str(fri), "trading_days_away": int(np.busday_count(d, fri))})  # fmt: skip
    if asset_class == "crypto":
        h = ((close.hour // 8) + 1) * 8
        nxt_f = close.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(hours=h)
        schedule.append({"event_id": f"funding:{nxt_f:%Y-%m-%dT%H}", "date": str(nxt_f.date()), "trading_days_away": 0})  # fmt: skip
        fr = get_series(ictx, "FUNDING")
        if fr is not None:
            cost["funding_last"] = _r(float(fr["value"].iloc[-1]), 6) or 0.0
    return {
        "asset_class": asset_class, "values": values, "holding_cost": cost,
        "schedule": schedule, "not_available": missing,
    }, events  # fmt: skip
