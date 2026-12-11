"""Portfolio backtest (spec 6.6.2, `portfolio_bt.py`).

For each symbol of the profile the ensemble is replayed causally (the same votes and combiner
as a scan, rules regime). At the close of every bar from the first walk-forward test bar on, the
sized ensemble signals (L6 ceilings) go through the allocator; the new weights are traded at the
next open with each symbol's fee and slippage, and shorts pay their carry. Reported for the
`full`, `validation` and `oos` slices (split date stored once under the family "portfolio", D12):
the metrics of 6.5 plus average gross and net exposure, turnover, effective number of bets
(1 / sum of squared risk contributions) and the largest cluster weight. Every bar's plan is
checked against every cap; `violations` counts the bars that break one (expected 0).
Benchmark: equal-weight buy-and-hold of the watchlist.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from yourtradinghelp.backtest.costs import get_cost_model
from yourtradinghelp.backtest.metrics import compute_metrics
from yourtradinghelp.backtest.walkforward import propose_split_date, split_index
from yourtradinghelp.ensemble.combiner import votes_from_signals
from yourtradinghelp.ensemble.compare import ensemble_frame
from yourtradinghelp.ensemble.regime import detect_regime
from yourtradinghelp.features import _math
from yourtradinghelp.portfolio.allocator import (
    Candidate,
    PortfolioCfgView,
    allocate,
    apply_turnover,
)
from yourtradinghelp.risk.sizing import size_position

LOOKBACK = 120
TOL = 1e-9


@dataclass
class PortfolioResult:
    symbols: list[str]
    equity: pd.DataFrame
    weights: pd.DataFrame
    slices: dict[str, dict[str, float]]
    violations: int
    checks: dict[str, int] = field(default_factory=dict)
    split_date: Any = None


def check_caps(
    w: dict[str, float], clusters: list[list[str]], pc: PortfolioCfgView, ceil: dict[str, float]
) -> list[str]:
    bad = []
    gross = sum(abs(x) for x in w.values())
    net = sum(w.values())
    if gross > pc.max_gross + TOL:
        bad.append("gross")
    if abs(net) > pc.max_net + TOL:
        bad.append("net")
    for s, x in w.items():
        if abs(x) > min(pc.max_position_pct, ceil.get(s, pc.max_position_pct)) + TOL:
            bad.append(f"position {s}")
    for g in clusters:
        if sum(abs(w.get(s, 0.0)) for s in g) > pc.max_cluster_weight + TOL:
            bad.append("cluster")
    if pc.sectors:
        sec: dict[str, float] = {}
        for s, x in w.items():
            k = pc.sectors.get(s, s)
            sec[k] = sec.get(k, 0.0) + abs(x)
        if any(v > pc.max_sector_weight + TOL for v in sec.values()):
            bad.append("sector")
    return bad


def _signals(
    store: Any, cfg: Any, profile: Any, sym: str, bars: pd.DataFrame, start: int
) -> pd.DataFrame:
    from yourtradinghelp.data.indicator_context import build_context
    from yourtradinghelp.scan import latest_signal_frame, strategy_perf
    from yourtradinghelp.strategies.registry import get_strategy

    ictx = build_context(store, cfg, profile, sym, bars)
    votes = []
    for key in profile.strategies:
        s = get_strategy(key)
        if s.is_trainable() or len(bars) < s.warmup() + 1:
            continue
        sig = latest_signal_frame(s, bars, ictx)
        votes.append(
            votes_from_signals(
                s.key,
                sig,
                s.regime_affinity,
                perf=strategy_perf(bars, sig, cfg, profile, s),
                long_flat=not s.short_capable,
            )
        )
    reg = detect_regime(bars)
    out = ensemble_frame(votes, reg, cfg.ensemble, start)
    out["regime"] = reg
    out["atr"] = _math.atr_wilder(bars, 14)
    return out


def portfolio_backtest(
    store: Any, cfg: Any, profile: Any, instruments: dict[str, Any] | None = None
) -> PortfolioResult:
    sources = [s for s in (cfg.data.primary, cfg.data.fallback) if s]
    syms, frames = [], {}
    for s in profile.watchlist or cfg.watchlist:
        b = store.read_bars(s, profile.timeframe, sources=sources, final_only=True)
        if len(b) > cfg.backtest.min_train_bars + 2 * cfg.backtest.test_block:
            syms.append(s)
            frames[s] = b
    if len(syms) < 2:
        raise ValueError("a portfolio backtest needs at least 2 symbols with enough bars")
    idx = frames[syms[0]].index
    for s in syms[1:]:
        idx = idx.intersection(frames[s].index)
    frames = {s: frames[s].loc[idx] for s in syms}
    n = len(idx)
    start = cfg.backtest.min_train_bars
    pc = PortfolioCfgView.from_config(cfg)
    alloc = profile.allocation or pc.allocation
    pc.allocation = alloc
    sig = {s: _signals(store, cfg, profile, s, frames[s], start) for s in syms}
    o = np.column_stack([frames[s]["open"].to_numpy(float) for s in syms])
    c = np.column_stack([frames[s]["close"].to_numpy(float) for s in syms])
    rets = np.vstack([np.zeros(len(syms)), c[1:] / c[:-1] - 1.0])
    yz = {}
    from yourtradinghelp.features.base import feature
    from yourtradinghelp.features.pipeline import FeatureStore

    for s in syms:
        yz[s] = (
            FeatureStore(frames[s])
            .frame([feature("yang_zhang", alias="yz", n=60)])["yz.vol"]
            .to_numpy(float)
        )
    costs = {
        s: get_cost_model(
            profile.cost_model, cfg.costs, (instruments or {}).get(s), symbol=s, shorts=cfg.shorts
        )
        for s in syms
    }
    cash = 100_000.0
    qty = np.zeros(len(syms))
    eq = np.empty(n)
    w_hist = np.zeros((n, len(syms)))
    gross_h, net_h, enb_h, clus_h = [], [], [], []
    traded = np.zeros(n)
    violations = 0
    checks = {"plans": 0, "gross": 0, "net": 0, "position": 0, "cluster": 0, "sector": 0}
    pending: dict[str, float] | None = None
    current: dict[str, float] = {}
    for t in range(n):
        if pending is not None:  # trade to the target weights at this open
            e_open = cash + float(qty @ o[t])
            for j, s in enumerate(syms):
                want = pending.get(s, 0.0) * e_open / o[t, j]
                dq = want - qty[j]
                if abs(dq) * o[t, j] < 1e-6:
                    continue
                px = costs[s].buy_price(o[t, j]) if dq > 0 else costs[s].sell_price(o[t, j])
                fee = costs[s].fee(abs(dq) * px)
                cash -= dq * px + fee
                qty[j] = want
                traded[t] += abs(dq) * px
            pending = None
        for j, s in enumerate(syms):  # short carry
            if qty[j] < 0:
                ts = idx[t].to_pydatetime()
                cash -= costs[s].holding_cost(
                    ts,
                    ts + pd.Timedelta(days=1),
                    -qty[j],
                    c[t, j],
                    -1,
                    365.0 / profile.periods_per_year,
                )
        eq[t] = cash + float(qty @ c[t])
        w_hist[t] = qty * c[t] / eq[t] if eq[t] > 0 else 0.0
        if t < start or t == n - 1:
            continue
        cands, ceil = [], {}
        for j, s in enumerate(syms):
            row = sig[s].iloc[t]
            if row["action"] not in ("BUY", "SELL"):
                continue
            # the HIGH_VOL haircut is applied once, as the halved vol target (6.6), not per position
            plan = size_position(
                str(row["action"]), c[t, j], float(row["atr"]), "RANGE", float(row["confidence"]),
                cfg.risk, allow_short=profile.allow_short, risk_per_trade=profile.risk_per_trade,
            )  # fmt: skip
            if plan is None:
                continue
            cands.append(
                Candidate(
                    s,
                    1 if row["action"] == "BUY" else -1,
                    float(row["confidence"]),
                    plan.size_pct_equity,
                )
            )
            ceil[s] = plan.size_pct_equity
        if not cands:
            target: dict[str, float] = {}
            clusters: list[list[str]] = []
            rc = {}
        else:
            cols = [syms.index(x.symbol) for x in cands]
            lo = max(1, t - LOOKBACK + 1)
            hv = any(str(sig[x.symbol]["regime"].iloc[t]) == "HIGH_VOL" for x in cands)
            p = allocate(
                cands, rets[lo : t + 1][:, cols], np.array([yz[x.symbol][t] for x in cands]), pc,
                periods=profile.periods_per_year, high_vol=hv,
            )  # fmt: skip
            target, clusters, rc = p.weights, p.clusters, p.risk_contrib
        new = apply_turnover(current, target, pc.rebalance_threshold)
        if check_caps(
            new, clusters, pc, {**ceil, **{k: pc.max_position_pct for k in new if k not in ceil}}
        ):
            new = target  # keeping an old weight would break a cap: trade to the plan
        bad = check_caps(new, clusters, pc, {**{k: pc.max_position_pct for k in new}, **ceil})
        checks["plans"] += 1
        for b in bad:
            checks[b.split()[0]] += 1
        violations += bool(bad)
        if new != current:
            pending = new
        current = new
        gross_h.append(sum(abs(v) for v in new.values()))
        net_h.append(sum(new.values()))
        rcv = np.array(list(rc.values())) if rc else np.zeros(0)
        enb_h.append(1.0 / float((rcv**2).sum()) if rcv.size and (rcv**2).sum() > 0 else 0.0)
        clus_h.append(max((sum(abs(new.get(s, 0.0)) for s in g) for g in clusters), default=0.0))
    split = store.get_split(profile.id, "*", "portfolio") or propose_split_date(
        pd.DatetimeIndex(idx), cfg.backtest.validation_fraction
    )
    store.write_split_once(profile.id, "*", "portfolio", split, cfg.backtest.validation_fraction)
    k = split_index(pd.DatetimeIndex(idx), split)
    bench = (c / c[0]).mean(axis=1) * 100_000.0
    slices = {}
    extra = {
        "avg_gross": float(np.mean(gross_h)) if gross_h else 0.0,
        "avg_net": float(np.mean(net_h)) if net_h else 0.0,
        "effective_bets": float(np.mean([x for x in enb_h if x > 0])) if any(enb_h) else 0.0,
        "max_cluster_weight": float(np.max(clus_h)) if clus_h else 0.0,
    }
    for name, (a, b) in {"full": (start, n), "validation": (start, k), "oos": (k, n)}.items():
        if b - a < 2:
            continue
        m = compute_metrics(
            eq[a:b], float(eq[a - 1]) if a > 0 else 100_000.0, profile.periods_per_year,
            trade_pnls=[], in_position=np.abs(w_hist[a:b]).sum(axis=1) > 0, traded_notional=float(traded[a:b].sum()),
        )  # fmt: skip
        bm = compute_metrics(
            bench[a:b], float(bench[a - 1]) if a > 0 else 100_000.0, profile.periods_per_year,
            trade_pnls=[], in_position=np.ones(b - a, dtype=bool), traded_notional=0.0,
        )  # fmt: skip
        m.pop("n_trades", None)
        m.pop("win_rate", None)
        m.pop("profit_factor", None)
        slices[name] = (
            m
            | {"benchmark_cagr": bm["cagr"], "benchmark_sharpe": bm["sharpe"]}
            | (extra if name == "full" else {})
        )
    weights = pd.DataFrame(w_hist, index=idx, columns=syms)
    equity = pd.DataFrame({"ts": idx, "equity": eq, "benchmark_equity": bench})
    return PortfolioResult(syms, equity, weights, slices, violations, checks, split)
