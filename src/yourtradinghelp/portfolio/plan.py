"""Today's portfolio plan (spec 6.6.2, 8.2 `GET /portfolio/plan`, `yth portfolio plan`).

After a scan, the sized ensemble signals of the profile go through the allocator, and the
turnover rule keeps the previous plan's weight unless a weight moved by more than
`rebalance_threshold`. The result is stored in `portfolio_plans` under the scan's `scan_id`
(a rerun replaces it). Every plan is checked against every cap; `violations` lists any breach.
The paper order generator reads this row and nothing else.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from yourtradinghelp.core.ids import canonical_json
from yourtradinghelp.data.store import naive_utc
from yourtradinghelp.portfolio.allocator import (
    Candidate,
    PortfolioCfgView,
    allocate,
    apply_turnover,
)
from yourtradinghelp.portfolio.portfolio_bt import LOOKBACK, check_caps

PLAN_COLUMNS = "profile_id, scan_id, ts, weights, clusters, target_vol, est_vol, gross, net"


@dataclass
class PlanRow:
    profile_id: str
    scan_id: str
    ts: datetime
    weights: dict[str, float]
    clusters: list[list[str]]
    target_vol: float
    est_vol: float
    gross: float
    net: float
    violations: list[str] = field(default_factory=list)

    def as_json(self) -> dict[str, Any]:
        return {
            "profile": self.profile_id, "scan_id": self.scan_id,
            "ts": pd.Timestamp(self.ts).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "weights": self.weights, "clusters": self.clusters, "target_vol": self.target_vol,
            "est_vol": self.est_vol, "gross": self.gross, "net": self.net,
            "violations": self.violations,
        }  # fmt: skip


def _row(r: pd.Series) -> PlanRow:
    return PlanRow(
        str(r["profile_id"]), str(r["scan_id"]), pd.Timestamp(r["ts"]).to_pydatetime(),
        {k: float(v) for k, v in json.loads(r["weights"]).items()}, json.loads(r["clusters"]),
        float(r["target_vol"]), float(r["est_vol"]), float(r["gross"]), float(r["net"]),
    )  # fmt: skip


def load_plan(store: Any, profile_id: str, scan_id: str | None = None) -> PlanRow | None:
    """The plan of `scan_id`, or the newest plan of the profile."""
    if scan_id:
        df = store.query_df(
            "SELECT * FROM portfolio_plans WHERE profile_id=? AND scan_id=?", [profile_id, scan_id]
        )
    else:
        df = store.query_df(
            "SELECT * FROM portfolio_plans WHERE profile_id=? ORDER BY ts DESC LIMIT 1",
            [profile_id],
        )
    return None if df.empty else _row(df.iloc[0])


def build_plan(
    store: Any, cfg: Any, profile: Any, scan_id: str, *, persist: bool = True
) -> PlanRow | None:
    """Allocate the sized signals of one scan. None when the scan has no ensemble rows."""
    from yourtradinghelp.features.base import feature
    from yourtradinghelp.features.pipeline import FeatureStore

    ens = store.query_df(
        "SELECT * FROM ensemble_signals WHERE profile_id=? AND scan_id=? ORDER BY symbol",
        [profile.id, scan_id],
    )
    if ens.empty:
        return None
    ts = pd.Timestamp(ens["ts"].max()).tz_localize("UTC")
    sources = [s for s in (cfg.data.primary, cfg.data.fallback) if s]
    pc = PortfolioCfgView.from_config(cfg)
    pc.allocation = profile.allocation or pc.allocation
    cands: list[Candidate] = []
    rets: list[np.ndarray] = []
    vols: list[float] = []
    ceil: dict[str, float] = {}
    high_vol = False
    for _, r in ens.iterrows():
        action = str(r["action"])
        if action not in ("BUY", "SELL") or not r["sizing"]:
            continue
        if action == "SELL" and not profile.allow_short:
            continue
        size = float(json.loads(r["sizing"]).get("size_pct_equity", 0.0))
        if size <= 0:
            continue
        sym = str(r["symbol"])
        bars = store.read_bars(sym, profile.timeframe, sources=sources, final_only=True)
        bars = bars[bars["close_ts"] <= ts]
        if len(bars) < 30:
            continue
        c = bars["close"].to_numpy(float)
        r_ = np.diff(c) / c[:-1]
        yz = FeatureStore(bars).frame([feature("yang_zhang", alias="yz", n=60)])["yz.vol"].iloc[-1]
        cands.append(Candidate(sym, 1 if action == "BUY" else -1, float(r["confidence"]), size))
        rets.append(r_[-LOOKBACK:])
        vols.append(float(yz) if np.isfinite(yz) else float(np.std(r_) * np.sqrt(252)))
        ceil[sym] = size
        high_vol = high_vol or str(r["regime"]) == "HIGH_VOL"
    if cands:
        t = min(len(x) for x in rets)
        mat = np.column_stack([x[-t:] for x in rets])
        plan = allocate(
            cands, mat, np.array(vols), pc, periods=profile.periods_per_year, high_vol=high_vol
        )
        target, clusters, est, tgt = plan.weights, plan.clusters, plan.est_vol, plan.target_vol
    else:
        target, clusters, est, tgt = {}, [], 0.0, pc.target_vol
    prev = store.query_df(
        "SELECT * FROM portfolio_plans WHERE profile_id=? AND ts < ? ORDER BY ts DESC LIMIT 1",
        [profile.id, naive_utc(ts.to_pydatetime())],
    )
    current = _row(prev.iloc[0]).weights if not prev.empty else {}
    new = apply_turnover(current, target, pc.rebalance_threshold)
    ceilings = {**{k: pc.max_position_pct for k in new}, **ceil}
    if check_caps(new, clusters, pc, ceilings):
        new = target  # a kept old weight would break a cap: trade to the plan
    bad = check_caps(new, clusters, pc, ceilings)
    row = PlanRow(
        profile.id, scan_id, ts.to_pydatetime(), new, clusters, tgt, est,
        float(sum(abs(v) for v in new.values())), float(sum(new.values())), bad,
    )  # fmt: skip
    if persist:
        store.execute(
            "DELETE FROM portfolio_plans WHERE profile_id=? AND scan_id=?", [profile.id, scan_id]
        )
        store.execute(
            f"INSERT INTO portfolio_plans ({PLAN_COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?)",
            [profile.id, scan_id, naive_utc(ts.to_pydatetime()), canonical_json(new),
             canonical_json(clusters), tgt, est, row.gross, row.net],
        )  # fmt: skip
    return row
