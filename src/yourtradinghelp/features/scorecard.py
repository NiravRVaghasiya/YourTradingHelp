"""Indicator scorecard (spec 6.2.5): out-of-sample predictive value of each causal indicator.

For every output of every causal indicator (default parameters) and for the forward 1-, 5- and
21-bar returns:
* IC: Spearman correlation between the indicator and the forward return;
* hit rate: share of bars where the sign of the indicator's causal z-score (against its
  expanding mean and standard deviation) matched the direction of the next move;
* stability: IC per calendar year, as the share of years whose IC has the sign of the overall IC;
* uniqueness: the IC of the part of the indicator the core pack cannot explain (the residual of a
  least-squares fit on the core-pack outputs, ranks used throughout); for a core-pack output
  itself it equals its IC.

shortcut: the scorecard is measured on the validation slice only (D12: the held-out slice is not
touched by anything that selects or ranks), not on each walk-forward test block, because an
indicator has nothing to train. `n_trials` is the number of (output, horizon) cells tested, and
`expected_best_ic` is the largest |IC| that many random indicators reach by luck (about
sqrt(2 ln N / T)), the same multiple-testing warning the strategy leaderboard shows.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from yourtradinghelp.core.ids import stable_hash
from yourtradinghelp.features.base import IndicatorContext
from yourtradinghelp.features.redundancy import indicator_matrix
from yourtradinghelp.features.registry import list_indicators

HORIZONS = (1, 5, 21)
MIN_ROWS = 60


def _rank(x: pd.DataFrame | pd.Series) -> Any:
    return x.rank(pct=True)


def _spearman(a: pd.Series, b: pd.Series) -> float:
    m = pd.concat([a, b], axis=1).dropna()
    if len(m) < MIN_ROWS or m.iloc[:, 0].nunique() < 2 or m.iloc[:, 1].nunique() < 2:
        return float("nan")
    return float(m.iloc[:, 0].rank().corr(m.iloc[:, 1].rank()))


def _zsign(x: pd.Series) -> pd.Series:
    mu, sd = x.expanding(30).mean(), x.expanding(30).std()
    return pd.Series(np.sign((x - mu) / sd.replace(0, np.nan)), index=x.index)


def score_matrix(
    matrix: pd.DataFrame, close: pd.Series, core_cols: list[str], *, horizons: tuple[int, ...] = HORIZONS
) -> pd.DataFrame:  # fmt: skip
    """One row per (output, horizon). `matrix` and `close` must already be cut to the slice."""
    core = (
        _rank(matrix[core_cols].dropna(axis=1, how="all"))
        if core_cols
        else pd.DataFrame(index=matrix.index)
    )
    fwd = {h: close.shift(-h) / close - 1.0 for h in horizons}
    rows: list[dict[str, Any]] = []
    for col in matrix.columns:
        x = matrix[col]
        if x.dropna().nunique() < 2:
            continue
        resid: pd.Series | None = None
        if col not in core_cols and core.shape[1] > 0:
            m = pd.concat(
                [_rank(x).rename("y"), core.drop(columns=[col], errors="ignore")], axis=1
            ).dropna()
            if len(m) > MIN_ROWS + core.shape[1]:
                a = np.column_stack([np.ones(len(m)), m.drop(columns="y").to_numpy(float)])
                beta, *_ = np.linalg.lstsq(a, m["y"].to_numpy(float), rcond=None)
                resid = pd.Series(m["y"].to_numpy(float) - a @ beta, index=m.index)
        z = _zsign(x)
        for h in horizons:
            ic = _spearman(x, fwd[h])
            if math.isnan(ic):
                continue
            both = pd.concat([z, np.sign(fwd[h])], axis=1).dropna()
            both = both[(both.iloc[:, 0] != 0) & (both.iloc[:, 1] != 0)]
            hit = (
                float((both.iloc[:, 0] == both.iloc[:, 1]).mean())
                if len(both) >= MIN_ROWS
                else float("nan")
            )
            by_year = []
            pair = pd.concat([x, fwd[h]], axis=1).dropna()
            for _, grp in pair.groupby(pd.DatetimeIndex(pair.index).year):
                v = _spearman(grp.iloc[:, 0], grp.iloc[:, 1]) if len(grp) >= 30 else float("nan")
                if not math.isnan(v):
                    by_year.append(v)
            stab = (
                float(np.mean([np.sign(v) == np.sign(ic) for v in by_year]))
                if by_year
                else float("nan")
            )
            if col in core_cols or resid is None:
                uniq = ic
            elif float(resid.std()) < 0.01:  # the core pack explains it: what is left is rounding
                uniq = 0.0
            else:
                uniq = _spearman(resid, fwd[h])
            rows.append(
                {
                    "output": col,
                    "horizon": h,
                    "ic": ic,
                    "hit_rate": hit,
                    "stability": stab,
                    "uniqueness": uniq,
                }
            )
    return pd.DataFrame(rows)


def compute_scorecard(
    store: Any, cfg: Any, profile: Any, symbol: str, *, ctx: IndicatorContext | None = None, persist: bool = True
) -> dict[str, Any]:  # fmt: skip
    """Score every causal indicator output for `symbol` on the validation slice and store the rows."""
    from yourtradinghelp.backtest.walkforward import propose_split_date, split_index
    from yourtradinghelp.data.indicator_context import build_context

    sources = [s for s in (cfg.data.primary, cfg.data.fallback) if s]
    bars = store.read_bars(symbol, profile.timeframe, sources=sources, final_only=True)
    if len(bars) < 400:
        raise ValueError(f"{symbol}: only {len(bars)} bars, the scorecard needs 400 or more")
    ictx = ctx or build_context(store, cfg, profile, symbol, bars)
    m = indicator_matrix(bars, ictx)
    stored = store.get_split(profile.id, symbol, "scorecard")
    split = stored or propose_split_date(
        pd.DatetimeIndex(bars.index), cfg.backtest.validation_fraction
    )
    if stored is None:
        store.write_split_once(
            profile.id, symbol, "scorecard", split, cfg.backtest.validation_fraction
        )
    k = split_index(pd.DatetimeIndex(bars.index), split)
    core_ids = {f"{c.id}.{o}" for c in list_indicators() if c.pack == "core" for o in c.outputs}
    core_cols = [c for c in m.columns if c in core_ids]
    sc = score_matrix(m.iloc[:k], bars["close"].iloc[:k], core_cols)
    n_trials = int(len(sc))
    t = max(k, 2)
    expected = math.sqrt(2 * math.log(max(n_trials, 2)) / t) if n_trials else 0.0
    if persist and n_trials:
        store.execute(
            "DELETE FROM indicator_scorecard WHERE symbol=? AND profile_id=?", [symbol, profile.id]
        )
        now = pd.Timestamp.now("UTC").tz_localize(None).to_pydatetime()

        def nn(v: Any) -> float | None:
            return None if v is None or math.isnan(float(v)) else float(v)

        for r in sc.to_dict("records"):
            out = str(r["output"])
            store.execute(
                "INSERT INTO indicator_scorecard VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [symbol, out, stable_hash(out.split(".")[0], "default"), int(r["horizon"]), nn(r["ic"]),
                 nn(r["hit_rate"]), nn(r["stability"]), nn(r["uniqueness"]), n_trials, now, profile.id],
            )  # fmt: skip
    return {
        "symbol": symbol,
        "profile": profile.id,
        "rows": sc,
        "n_trials": n_trials,
        "expected_best_ic": expected,
        "slice": "validation",
        "split_date": str(split),
    }
