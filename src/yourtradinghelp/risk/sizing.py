"""L6 position sizing (spec 6.6). Pure functions: no I/O, no clock.

    stop   = entry - k_stop   x ATR14        target = entry + k_target x ATR14
    size   = min(risk_per_trade x entry / (k_stop x ATR14), max_position_pct)   (fraction of equity)

`entry` is the signal-bar close (the next-open estimate). HIGH_VOL halves the size. A confidence
below `min_plan_confidence` gives no plan, and so does a SELL when the profile does not allow
shorts (the signal is shown but not sized). Shorts mirror the long rules; borrow costs and the
short eligibility screen arrive with `shorts.py` (Week 8, deviation 55). Sizes are fractions of
equity (0.095 = 9.5%). FX/CFD lot conversion arrives with those profiles (Weeks 6-7).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from yourtradinghelp.core.config import RiskCfg
from yourtradinghelp.core.schemas import EnsembleSignal, PositionPlan


def size_position(
    action: str,
    entry: float,
    atr: float,
    regime: str,
    confidence: float,
    risk: RiskCfg,
    *,
    allow_short: bool = False,
    risk_per_trade: float | None = None,
) -> PositionPlan | None:
    if action not in ("BUY", "SELL") or (action == "SELL" and not allow_short):
        return None
    if confidence < risk.min_plan_confidence:
        return None
    if not (math.isfinite(entry) and math.isfinite(atr)) or entry <= 0 or atr <= 0:
        return None
    dist = risk.k_stop * atr
    sign = 1.0 if action == "BUY" else -1.0
    stop = entry - sign * dist
    if stop <= 0:  # a long stop at or below zero: the ATR is too large for the price
        return None
    target = entry + sign * risk.k_target * atr
    if target <= 0:
        target = 0.0
    r = risk.risk_per_trade if risk_per_trade is None else risk_per_trade
    size = min(r * entry / dist, risk.max_position_pct)
    if regime == "HIGH_VOL":
        size *= risk.high_vol_scale
    return PositionPlan(
        entry_ref=float(entry),
        stop=float(stop),
        target=float(target),
        size_pct_equity=float(size),
        risk_pct_equity=float(size * dist / entry),
    )


def scale_to_gross(signals: Sequence[EnsembleSignal], max_gross: float) -> float:
    """Scale every plan pro rata when the summed sizes exceed `max_gross` (spec 6.6).

    Mutates the signals' plans and returns the applied factor (1.0 when nothing was scaled).
    """
    total = sum(s.sizing.size_pct_equity for s in signals if s.sizing is not None)
    if total <= max_gross or total <= 0:
        return 1.0
    f = max_gross / total
    for s in signals:
        if s.sizing is not None:
            s.sizing = s.sizing.model_copy(
                update={
                    "size_pct_equity": s.sizing.size_pct_equity * f,
                    "risk_pct_equity": s.sizing.risk_pct_equity * f,
                }
            )
    return f
