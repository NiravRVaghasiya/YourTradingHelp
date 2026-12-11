"""Weighted vote combiner (spec 6.4).

    s_i in {-1, 0, +1} (SELL / HOLD / BUY), confidence c_i
    perf_i  = rolling out-of-sample Sharpe over the last 126 bars, floored at 0 (0 on cold start)
    w_i     = softmax(perf_i / tau) * regime_affinity_i[regime_t] * prior_i       (tau = 0.5)
    score_t = sum(w_i s_i c_i) / sum(w_i)                                         in [-1, 1]
    action  = BUY if score >= theta, SELL if score <= -theta, else HOLD           (theta = 0.25)
    conf_t  = |score_t| * agreement_t   (share of weight voting with the sign of the score)

Redundancy cap: strategies whose signal states correlate above 0.7 over the last 126 bars form
a group that gets at most max(25%, 1 / number of groups) of the weight. Evidence-gated strategies
share one 25% cap and are left out of `agreement`. Variants: `perf_weighted` (default),
`equal_weight` (priors only), `regime_only` (affinity x prior).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from yourtradinghelp.core.enums import Regime

STATE = {"BUY": 1.0, "HOLD": 0.0, "SELL": -1.0}
METHODS = ("perf_weighted", "equal_weight", "regime_only")
MIN_CORR_BARS = 30


@dataclass
class Vote:
    key: str
    state: np.ndarray  # +1 / 0 / -1 per bar
    confidence: np.ndarray
    affinity: dict[Regime, float]
    prior: float = 1.0
    gated: bool = False  # evidence gate not open yet (sentiment voter)
    perf: np.ndarray | None = None  # rolling OOS Sharpe per bar, NaN = not enough history


def votes_from_signals(
    key: str,
    signals: pd.DataFrame,
    affinity: dict[Regime, float],
    prior: float = 1.0,
    gated: bool = False,
    perf: pd.Series | None = None,
    *,
    long_flat: bool = False,
) -> Vote:
    state = signals["action"].map(STATE).to_numpy(float)
    if long_flat:  # a long/flat strategy's SELL means "out of the market", not bearish (D168)
        state = np.where(state < 0, 0.0, state)
    return Vote(
        key,
        state,
        signals["confidence"].to_numpy(float),
        affinity,
        prior,
        gated,
        None if perf is None else perf.to_numpy(float),
    )


def counted(strategy_key: str, action: str, confidence: float) -> bool:
    """Whether a stored vote moved the score (D168): one at zero confidence (no data, flat) or a
    long/flat strategy's SELL (out of the market) did not, so it neither agrees nor dissents."""
    from yourtradinghelp.strategies.registry import get_strategy

    if confidence <= 0:
        return False
    return action != "SELL" or get_strategy(strategy_key).short_capable


def rolling_sharpe(returns: pd.Series, lookback: int = 126, periods: int = 252) -> pd.Series:
    """Rolling Sharpe of realised out-of-sample returns, floored at 0; NaN until `lookback` bars."""
    m = returns.rolling(lookback, min_periods=lookback).mean()
    s = returns.rolling(lookback, min_periods=lookback).std(ddof=1)
    sh = (m / s.where(s > 0)).where(s > 0, 0.0) * np.sqrt(periods)
    out: pd.Series = sh.where(m.notna()).clip(lower=0.0)
    return out


@dataclass
class Combined:
    score: float
    action: str
    confidence: float
    agreement: float
    weights: dict[str, float]
    groups: list[list[str]] = field(default_factory=list)


def _softmax(x: np.ndarray, tau: float) -> np.ndarray:
    z = x / tau
    z = z - float(np.max(z))
    e = np.exp(z)
    return np.asarray(e / e.sum())


def _groups(states: np.ndarray, i: int, lookback: int, thr: float) -> list[list[int]]:
    k = states.shape[0]
    lo = max(0, i - lookback + 1)
    win = states[:, lo : i + 1]
    parent = list(range(k))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if win.shape[1] >= MIN_CORR_BARS:
        sd = win.std(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(win)
        for a in range(k):
            for b in range(a + 1, k):
                if sd[a] > 0 and sd[b] > 0 and corr[a, b] > thr:
                    parent[find(a)] = find(b)
    out: dict[int, list[int]] = {}
    for a in range(k):
        out.setdefault(find(a), []).append(a)
    return list(out.values())


def combine_at(
    votes: list[Vote],
    regime: Regime,
    i: int,
    *,
    method: str = "perf_weighted",
    theta: float = 0.25,
    tau: float = 0.5,
    group_corr: float = 0.7,
    group_cap: float = 0.25,
    perf_lookback: int = 126,
) -> Combined:
    if method not in METHODS:
        raise ValueError(f"unknown combiner method {method!r}")
    if not votes:
        raise ValueError("no votes")
    states = np.vstack([v.state for v in votes])
    conf = np.array([v.confidence[i] for v in votes])
    s = states[:, i]
    affinity = np.array([v.affinity[regime] for v in votes])
    prior = np.array([v.prior for v in votes])
    if method == "perf_weighted":
        perf = np.array(
            [0.0 if (v.perf is None or np.isnan(v.perf[i])) else max(v.perf[i], 0.0) for v in votes]
        )
        base = _softmax(perf, tau)  # cold start (all 0) is uniform
    else:
        base = np.full(len(votes), 1.0 / len(votes))
    w = base * (1.0 if method == "equal_weight" else affinity) * prior
    if w.sum() <= 0:
        w = np.full(
            len(votes), 1.0
        )  # every affinity is 0: fall back to uniform rather than divide by zero
    live = [k for k, v in enumerate(votes) if not v.gated]
    gated = [k for k, v in enumerate(votes) if v.gated]
    groups: list[list[int]] = []
    if live:
        sub = _groups(states[live], i, perf_lookback, group_corr)
        groups = [[live[x] for x in g] for g in sub]
    n_live = len(groups)
    caps = [
        max(group_cap, 1.0 / max(n_live, 1))
    ] * n_live  # a fixed 25% cannot hold with fewer than 4 groups
    if gated:
        groups.append(gated)
        caps.append(group_cap)
    if len(groups) > 1:
        w = _cap_groups(w, groups, caps)
    w = w / w.sum()
    score = float(np.clip((w * s * conf).sum(), -1.0, 1.0))
    action = "BUY" if score >= theta else "SELL" if score <= -theta else "HOLD"
    live_w = w[live].sum() if live else 0.0
    sign = np.sign(score)
    agree = (
        float(w[[k for k in live if s[k] == sign]].sum() / live_w)
        if (live_w > 0 and sign != 0)
        else 0.0
    )
    return Combined(
        score, action, abs(score) * agree, agree,
        {v.key: float(wi) for v, wi in zip(votes, w, strict=True)},
        [[votes[k].key for k in g] for g in groups if len(g) > 1],
    )  # fmt: skip


def _cap_groups(w: np.ndarray, groups: list[list[int]], caps: list[float]) -> np.ndarray:
    """Scale groups above their cap of the total down to it; the others share the freed weight."""
    w = w.copy()
    total = w.sum()
    for _ in range(len(groups) + 2):
        share = [float(np.sum(w[np.asarray(g)])) / float(total) for g in groups]
        over = [j for j, (s, c) in enumerate(zip(share, caps, strict=True)) if s > c + 1e-12]
        if not over:
            break
        fixed = sum(caps[j] for j in over)
        rest = [j for j in range(len(groups)) if j not in over]
        rest_sum = sum(w[groups[j]].sum() for j in rest)
        if fixed >= 1.0 - 1e-12 or rest_sum <= 0:
            break
        for j in over:
            w[groups[j]] *= caps[j] * total / w[groups[j]].sum()
        for j in rest:
            w[groups[j]] *= total * (1.0 - fixed) / rest_sum
    return w
