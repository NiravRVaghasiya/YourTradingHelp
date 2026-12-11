"""Portfolio allocator (spec 6.6.2): one plan per profile across the whole watchlist.

Steps, in order, at each decision bar:
 1. candidates: symbols with a sized BUY (or SELL when shorting is on), each with its L6 ceiling
 2. base weights `equal | inverse_vol | risk_parity` (risk parity: equal risk contribution on a
    Ledoit-Wolf shrunk 120-bar covariance), scaled by confidence from 0.5x to 1x
 3. correlation clusters (average linkage on 1 - rho over 120 bars, cut at rho = 0.7), each
    capped at `max_cluster_weight`; sectors at `max_sector_weight` (only with a sector map);
    the excess goes pro rata to the others, never above a position's ceiling
 4. volatility targeting to `target_vol` (halved in HIGH_VOL), scalar capped at 1.0 unless
    `allow_vol_target_leverage`, then `max_gross` and `max_net`
 5. per-position ceiling: min(L6 size, `max_position_pct`), applied throughout (steps 2-4 only
    reallocate within the ceilings or scale down)
 6. turnover: a weight changes only when it moves by more than `rebalance_threshold`
Weights are signed fractions of equity (+ long, - short).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

CLUSTER_RHO = 0.7


@dataclass(frozen=True)
class Candidate:
    symbol: str
    side: int  # +1 long, -1 short
    confidence: float
    ceiling: float  # L6 size as a fraction of equity (> 0)


@dataclass
class PortfolioCfgView:
    allocation: str = "risk_parity"
    target_vol: float = 0.12
    max_cluster_weight: float = 0.40
    max_sector_weight: float = 0.35
    cluster_corr: float = CLUSTER_RHO
    max_gross: float = 1.0
    max_net: float = 1.0
    rebalance_threshold: float = 0.02
    allow_vol_target_leverage: bool = False
    max_position_pct: float = 0.20
    sectors: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: Any) -> PortfolioCfgView:
        p = cfg.portfolio.model_dump()
        keys = cls.__dataclass_fields__
        kw = {k: p[k] for k in keys if k in p}
        kw["max_position_pct"] = cfg.risk.max_position_pct
        return cls(**kw)


@dataclass
class Plan:
    weights: dict[str, float]
    clusters: list[list[str]]
    est_vol: float
    target_vol: float
    gross: float
    net: float
    risk_contrib: dict[str, float]
    scale: float


def ledoit_wolf(x: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf (2004) shrinkage of the sample covariance towards a scaled identity."""
    t, n = x.shape
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / t
    mu = np.trace(s) / n
    f = mu * np.eye(n)
    d2 = float(((s - f) ** 2).sum())
    b2 = float(sum(((np.outer(r, r) - s) ** 2).sum() for r in xc) / t**2)
    b2 = min(b2, d2)
    k = b2 / d2 if d2 > 0 else 1.0
    return np.asarray(k * f + (1 - k) * s)


def risk_parity(cov: np.ndarray, iters: int = 500, tol: float = 1e-10) -> np.ndarray:
    """Long-only equal-risk-contribution weights summing to 1 (multiplicative fixed point)."""
    w = 1.0 / np.sqrt(np.diag(cov))
    w /= w.sum()
    for _ in range(iters * 4):
        rc = w * (cov @ w)
        if float(np.min(rc)) <= 0:
            break
        new = w * np.sqrt(rc.mean() / rc)  # multiplicative step towards equal contributions
        new /= new.sum()
        if np.abs(new - w).max() < tol:
            w = new
            break
        w = new
    return w


def risk_contributions(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    tot = float(w @ cov @ w)
    if tot <= 0:
        return np.zeros(len(w))
    return np.asarray(w * (cov @ w) / tot)


def clusters_of(corr: np.ndarray, rho: float = CLUSTER_RHO) -> list[list[int]]:
    n = len(corr)
    if n == 1:
        return [[0]]
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    d = np.clip(1.0 - corr, 0.0, 2.0)
    np.fill_diagonal(d, 0.0)
    z = linkage(squareform(d, checks=False), method="average")
    lab = fcluster(z, t=1.0 - rho, criterion="distance")
    out: dict[int, list[int]] = {}
    for i, g in enumerate(lab):
        out.setdefault(int(g), []).append(i)
    return list(out.values())


def cap_groups(w: np.ndarray, ceil: np.ndarray, groups: list[list[int]], cap: float) -> np.ndarray:
    """Cap each group's gross weight at `cap`; spread the excess pro rata over uncapped positions
    with room under their ceiling (what cannot be placed stays in cash)."""
    w = w.copy()
    for _ in range(len(groups) + 3):
        excess = 0.0
        capped: set[int] = set()
        for g in groups:
            s = float(np.abs(w[g]).sum())
            if s > cap + 1e-12:
                w[g] *= cap / s
                excess += s - cap
            if float(np.abs(w[g]).sum()) >= cap - 1e-12:
                capped.update(g)
        if excess <= 1e-12:
            break
        room_idx = [i for i in range(len(w)) if i not in capped and abs(w[i]) < ceil[i] - 1e-12]
        if not room_idx:
            break
        base = np.abs(w[room_idx])
        share = base / base.sum() if base.sum() > 0 else np.full(len(room_idx), 1 / len(room_idx))
        for j, i in enumerate(room_idx):
            add = min(excess * share[j], ceil[i] - abs(w[i]))
            w[i] += np.sign(w[i]) * add if w[i] != 0 else add
    return w


def allocate(
    cands: list[Candidate],
    returns: np.ndarray,  # T x N daily returns of the candidates (last 120 bars)
    vols: np.ndarray,  # N annual Yang-Zhang vol (60)
    pc: PortfolioCfgView,
    *,
    periods: int = 252,
    high_vol: bool = False,
) -> Plan:
    n = len(cands)
    syms = [c.symbol for c in cands]
    if n == 0:
        return Plan({}, [], 0.0, pc.target_vol, 0.0, 0.0, {}, 0.0)
    side = np.array([c.side for c in cands], float)
    ceil = np.minimum(np.array([c.ceiling for c in cands], float), pc.max_position_pct)
    r = np.nan_to_num(np.asarray(returns, float))
    cov = ledoit_wolf(r) if len(r) > n + 2 else np.diag(np.maximum(np.var(r, axis=0), 1e-8))
    cov = cov + np.eye(n) * 1e-12
    if pc.allocation == "equal":
        base = np.full(n, 1.0 / n)
    elif pc.allocation == "inverse_vol":
        iv = 1.0 / np.maximum(vols, 1e-6)
        base = iv / iv.sum()
    else:
        # signed returns: a short's risk contribution uses its negated return series
        base = risk_parity(cov * np.outer(side, side))
    conf = np.clip(np.array([c.confidence for c in cands], float), 0.0, 1.0)
    w = base * (0.5 + 0.5 * conf)
    w = np.minimum(w, ceil)  # ceilings first: steps 2-4 only reallocate below them
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    groups = clusters_of(corr * np.outer(side, side), pc.cluster_corr)
    w = cap_groups(w, ceil, groups, pc.max_cluster_weight)
    if pc.sectors:
        sec: dict[str, list[int]] = {}
        for i, s in enumerate(syms):
            sec.setdefault(pc.sectors.get(s, s), []).append(i)
        w = cap_groups(w, ceil, list(sec.values()), pc.max_sector_weight)
    signed = w * side
    est = float(np.sqrt(max(signed @ cov @ signed, 0.0)) * np.sqrt(periods))
    target = pc.target_vol * (0.5 if high_vol else 1.0)
    scale = target / est if est > 0 else 1.0
    if not pc.allow_vol_target_leverage:
        scale = min(scale, 1.0)
    signed = signed * scale
    gross = float(np.abs(signed).sum())
    if gross > pc.max_gross:
        signed *= pc.max_gross / gross
    net = float(signed.sum())
    if abs(net) > pc.max_net:
        signed *= pc.max_net / abs(net)
    signed = np.clip(signed, -ceil, ceil)
    est_after = float(np.sqrt(max(signed @ cov @ signed, 0.0)) * np.sqrt(periods))
    rc = risk_contributions(signed, cov)
    return Plan(
        {s: float(x) for s, x in zip(syms, signed, strict=True)},
        [[syms[i] for i in g] for g in groups], est_after, target,
        float(np.abs(signed).sum()), float(signed.sum()),
        {s: float(x) for s, x in zip(syms, rc, strict=True)}, float(scale),
    )  # fmt: skip


def apply_turnover(
    current: dict[str, float], target: dict[str, float], threshold: float
) -> dict[str, float]:
    """Keep the current weight unless the target differs by more than `threshold` (a position
    that leaves the plan entirely is always closed)."""
    out: dict[str, float] = {}
    for s in set(current) | set(target):
        cur, tgt = current.get(s, 0.0), target.get(s, 0.0)
        if tgt == 0.0 or abs(tgt - cur) > threshold:
            out[s] = tgt
        else:
            out[s] = cur
    return {s: w for s, w in out.items() if w != 0.0}
