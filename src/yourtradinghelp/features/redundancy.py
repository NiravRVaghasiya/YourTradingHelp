"""Redundancy control (spec 6.2.4): Spearman correlation between causal indicator outputs and
clusters at |rho| > threshold (default 0.85).

shortcut: the spec picks each cluster's representative by scorecard result; the scorecard
arrives in Week 3, so the representative is the output of the lowest pack rank
(core, pro, underrated, community), then the fewest missing values, then the name.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from yourtradinghelp.features.base import IndicatorContext
from yourtradinghelp.features.registry import list_indicators

PACK_RANK = {"core": 0, "pro": 1, "underrated": 2, "community": 3}


@dataclass
class RedundancyReport:
    threshold: float
    columns: list[str]
    corr: pd.DataFrame
    clusters: list[list[str]]  # clusters of size > 1, representative first
    representatives: list[str]  # one output per cluster, singletons included

    def as_dict(self) -> dict[str, object]:
        return {
            "threshold": self.threshold,
            "n_outputs": len(self.columns),
            "clusters": self.clusters,
            "representatives": self.representatives,
        }


def indicator_matrix(
    bars: pd.DataFrame, ctx: IndicatorContext | None = None, packs: list[str] | None = None
) -> pd.DataFrame:
    """One column per causal output with its default parameters, named `<id>.<output>`."""
    cols: dict[str, pd.Series] = {}
    # default: the daily packs; session packs (Week 6) need intraday bars and a calendar
    packs = packs or list(PACK_RANK)
    for cls in list_indicators():
        if not cls.causal or cls.pack not in packs:
            continue
        if "benchmark" in cls.inputs and (ctx is None or ctx.benchmark is None):
            continue
        out = cls().run(bars, ctx)
        for c in out.columns:
            cols[f"{cls.id}.{c}"] = out[c]
    return pd.DataFrame(cols, index=bars.index)


def redundancy_report(matrix: pd.DataFrame, threshold: float = 0.85) -> RedundancyReport:
    m = matrix.dropna(axis=0, how="any")
    m = m.loc[:, m.nunique() > 1]  # constant columns have no rank correlation
    corr = m.corr(method="spearman")
    names = list(corr.columns)
    parent = {n: n for n in names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    arr = corr.abs().to_numpy()
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if arr[i, j] > threshold:
                parent[find(names[i])] = find(names[j])
    groups: dict[str, list[str]] = {}
    for n in names:
        groups.setdefault(find(n), []).append(n)

    rank = {f"{c.id}.{o}": PACK_RANK.get(c.pack, 9) for c in list_indicators() for o in c.outputs}

    def key(n: str) -> tuple[int, int, str]:
        return (rank.get(n, 9), int(matrix[n].isna().sum()), n)

    clusters = [sorted(g, key=key) for g in groups.values()]
    reps = sorted(c[0] for c in clusters)
    multi = sorted((c for c in clusters if len(c) > 1), key=lambda c: (-len(c), c[0]))
    return RedundancyReport(threshold, names, corr, multi, reps)


def dedupe_columns(report: RedundancyReport) -> list[str]:
    """Outputs to keep for ML when `indicators.dedupe` is on: one per cluster."""
    return list(report.representatives)


def finite_share(matrix: pd.DataFrame) -> float:
    return float(np.isfinite(matrix.to_numpy()).mean())
