"""Live-vs-backtest tracking and decay flags (spec 6.10, `tracking.py`).

* Backtest equity "for the same period and rules" is a shadow book: the stored portfolio plans
  are traded at the next bar's open with the profile's cost model, exactly as the portfolio
  backtest trades, from the same starting equity and with fractional quantities.
* Tracking error: annualised standard deviation of the daily return difference.
* Slippage: signed difference between the paper fill and the model fill (what the cost model
  would have charged at that bar's open), in basis points, positive = worse than the model.
* Decay: a strategy whose rolling 126-bar paper Sharpe is below the lower bound of its backtest
  interval (`stat_checks.ci_low`) at 2 checks in a row is flagged.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from yourtradinghelp.backtest.costs import get_cost_model
from yourtradinghelp.core.ids import canonical_json
from yourtradinghelp.paper.local_broker import START_EQUITY

DECAY_WINDOW = 126
DECAY_CHECKS = 2


def shadow_equity(
    store: Any, cfg: Any, profile: Any, instruments: dict[str, Any], *, start_equity: float = START_EQUITY
) -> pd.Series:  # fmt: skip
    """Daily equity of the shadow book (index: bar open `ts`)."""
    plans = store.query_df(
        "SELECT ts, weights FROM portfolio_plans WHERE profile_id=? ORDER BY ts", [profile.id]
    )
    if plans.empty:
        return pd.Series(dtype=float)
    syms = sorted({s for w in plans["weights"] for s in json.loads(w)})
    if not syms:
        return pd.Series(dtype=float)
    bars = {s: store.read_bars(s, profile.timeframe, final_only=True) for s in syms}
    costs = {
        s: get_cost_model(profile.cost_model, cfg.costs, instruments.get(s), symbol=s, shorts=cfg.shorts)
        for s in syms
    }  # fmt: skip
    t0 = pd.Timestamp(plans["ts"].iloc[0]).tz_localize("UTC")
    idx = bars[syms[0]].index
    for s in syms[1:]:
        idx = idx.intersection(bars[s].index)
    idx = idx[idx >= t0]
    pend = {
        pd.Timestamp(r.ts).tz_localize("UTC"): json.loads(r.weights) for r in plans.itertuples()
    }
    cash, qty = start_equity, dict.fromkeys(syms, 0.0)
    out: dict[pd.Timestamp, float] = {}
    target: dict[str, float] | None = None
    last_close_ts = None
    for t in idx:
        b = {s: bars[s].loc[t] for s in syms}
        if target is not None:
            eq = cash + sum(qty[s] * float(b[s]["open"]) for s in syms)
            for s in syms:
                want = target.get(s, 0.0) * eq / float(b[s]["open"])
                dq = want - qty[s]
                if abs(dq) * float(b[s]["open"]) < 1e-6:
                    continue
                px = (
                    costs[s].buy_price(float(b[s]["open"]))
                    if dq > 0
                    else costs[s].sell_price(float(b[s]["open"]))
                )
                cash -= dq * px + costs[s].fee(abs(dq) * px)
                qty[s] = want
            target = None
        out[t] = cash + sum(qty[s] * float(b[s]["close"]) for s in syms)
        close = b[syms[0]]["close_ts"]
        for pts in sorted(pend):
            if pts <= close and (last_close_ts is None or pts > last_close_ts):
                target = pend[pts]
        last_close_ts = close
    return pd.Series(out, dtype=float)


def tracking_error(
    paper: pd.Series, shadow: pd.Series, periods: int = 252
) -> dict[str, float | None]:
    both = pd.concat([paper.rename("p"), shadow.rename("b")], axis=1).dropna()
    if len(both) < 3:
        return {"tracking_error": None, "final_gap": None, "n": float(len(both))}
    d = both["p"].pct_change().dropna() - both["b"].pct_change().dropna()
    return {
        "tracking_error": float(d.std(ddof=1) * np.sqrt(periods)),
        "final_gap": float(both["p"].iloc[-1] / both["b"].iloc[-1] - 1.0),
        "n": float(len(both)),
    }


def slippage_bps(fill_px: float, raw_open: float, side: str, cost: Any) -> float:
    """Paper fill against the model's fill at the same bar, in bps (+ = worse than the model)."""
    model = cost.buy_price(raw_open) if side == "buy" else cost.sell_price(raw_open)
    sign = 1.0 if side == "buy" else -1.0
    return float(sign * (fill_px - model) / model * 1e4)


def rolling_sharpe(r: np.ndarray, window: int = DECAY_WINDOW, periods: int = 252) -> float | None:
    if len(r) < window:
        return None
    x = r[-window:]
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(periods)) if sd > 0 else None


def check_decay(
    store: Any, state: Any, returns: dict[str, np.ndarray], ci_low: dict[str, float], *, periods: int = 252
) -> list[str]:  # fmt: skip
    """One decay check. A strategy is flagged when this check and the previous one both found its
    rolling paper Sharpe below the lower bound of its backtest interval. Each check is recorded
    in `paper_events` (type `info`, kind `decay_check`); a flag is recorded as `decay`."""
    flagged: list[str] = []
    for key, r in returns.items():
        sh = rolling_sharpe(np.asarray(r, float), periods=periods)
        lo = ci_low.get(key)
        if sh is None or lo is None:
            continue
        below = sh < lo
        prev = store.query_one(
            "SELECT json_extract_string(detail,'$.below') FROM paper_events WHERE \"type\"='info' "
            "AND json_extract_string(detail,'$.kind')='decay_check' "
            "AND json_extract_string(detail,'$.strategy')=? ORDER BY ts DESC LIMIT 1",
            [key],
        )
        state.event(
            "info",
            {"kind": "decay_check", "strategy": key, "below": below, "sharpe": sh, "ci_low": lo},
        )
        if below and prev is not None and prev[0] == "true":
            flagged.append(key)
            state.event("decay", {"strategy": key, "sharpe": sh, "ci_low": lo})
    return flagged


def report(
    store: Any, cfg: Any, profile: Any, instruments: dict[str, Any], broker: str
) -> dict[str, Any]:
    """Everything the Paper trading app's tracking panel shows."""
    df = store.query_df(
        'SELECT "date", equity FROM paper_equity WHERE broker=? AND profile_id=\'*\' ORDER BY "date"',
        [broker],
    )
    paper = (
        pd.Series(df["equity"].to_numpy(float), index=pd.to_datetime(df["date"]))
        if len(df)
        else pd.Series(dtype=float)
    )
    shadow = shadow_equity(store, cfg, profile, instruments)
    if len(shadow):
        shadow.index = (
            pd.DatetimeIndex(shadow.index).tz_convert("UTC").tz_localize(None).normalize()
        )
    te = tracking_error(paper, shadow, profile.periods_per_year)
    ev = store.query_df(
        "SELECT detail FROM paper_events WHERE \"type\"='decay' ORDER BY ts DESC LIMIT 50"
    )
    return {
        "profile": profile.id, **te,
        "paper": [{"date": str(pd.Timestamp(str(i)).date()), "equity": float(v)} for i, v in paper.items()],
        "backtest": [{"date": str(pd.Timestamp(str(i)).date()), "equity": float(v)} for i, v in shadow.items()],
        "decaying": [json.loads(d)["strategy"] for d in ev["detail"]],
        "note": "backtest equity is a shadow book that trades the stored plans with the backtest's cost model",
    }  # fmt: skip


__all__ = [
    "canonical_json",
    "check_decay",
    "report",
    "shadow_equity",
    "slippage_bps",
    "tracking_error",
]
