"""Leaderboard statistics (spec 6.5, `leaderboard.py` + `stats.py`), per profile and symbol.

For one (profile, symbol) the tested configurations are every strategy run stored for it (a
strategy key is one parameter set) plus every grid cell of a robustness sweep. With D12:
  * PBO uses the VALIDATION-slice daily returns of those configurations, aligned on common dates.
  * Each strategy's bootstrap interval and Deflated Sharpe use its OUT-OF-SAMPLE returns, and
    the Deflated Sharpe is deflated by the full trial count of the symbol.
  * The badge uses `stats.trust_badge`. Results are written to `stat_checks` keyed by the OOS
    run id, so the leaderboard, the scorecard and the Backtest Auditor read one set of numbers.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from yourtradinghelp.backtest.stats import (
    bootstrap_ci,
    deflated_sharpe,
    pbo,
    sharpe_of,
    trust_badge,
)
from yourtradinghelp.core.config import StatsCfg
from yourtradinghelp.data.store import Store


def _daily_returns(store: Store, run_id: str) -> pd.Series:
    eq = store.query_df("SELECT ts, equity FROM equity_curves WHERE run_id=? ORDER BY ts", [run_id])
    if eq.empty:
        return pd.Series(dtype=float)
    s = pd.Series(eq["equity"].to_numpy(float), index=pd.DatetimeIndex(pd.to_datetime(eq["ts"])))
    daily = s.groupby(
        pd.DatetimeIndex(s.index).normalize()
    ).last()  # intraday runs: last equity of each day
    return daily.pct_change().dropna()


def grid_trials(store: Store, strategy_key: str) -> int:
    df = store.query_df("SELECT grid FROM robustness_runs WHERE strategy_key=?", [strategy_key])
    n = 0
    for g in df["grid"]:
        axes = (json.loads(g) if isinstance(g, str) else g).get("axes", [])
        if len(axes) == 2:
            n = max(n, len(axes[0]) * len(axes[1]))
    return n


def compute_stat_checks(
    store: Store, profile_id: str, symbol: str, periods: int, cfg: StatsCfg, *, persist: bool = True
) -> dict[str, dict[str, Any]]:
    """Statistics for every OOS run of (profile, symbol); returns {oos run_id: checks}."""
    runs = store.query_df(
        "SELECT run_id, strategy_key, slice, n_trades, created_at FROM backtest_runs "
        "WHERE profile_id=? AND symbol=? AND slice IN ('validation','oos') ORDER BY created_at",
        [profile_id, symbol],
    )
    if runs.empty:
        return {}
    latest = runs.groupby(["strategy_key", "slice"]).tail(1)
    grids = store.query_df("SELECT run_id FROM robustness_runs")
    # run ids are content hashes (bars, config, code), so the same ids give the same numbers
    key = (
        str(store.data_dir), profile_id, symbol, periods, cfg.model_dump_json(),
        tuple(sorted(latest["run_id"].astype(str))), tuple(sorted(grids["run_id"].astype(str))),
    )  # fmt: skip
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    out = _compute(store, latest, periods, cfg, persist)
    if len(_CACHE) > 256:
        _CACHE.clear()
    _CACHE[key] = out
    return out


_CACHE: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}


def _compute(
    store: Store, latest: pd.DataFrame, periods: int, cfg: StatsCfg, persist: bool
) -> dict[str, dict[str, Any]]:
    val = latest[latest["slice"] == "validation"]
    oos = latest[latest["slice"] == "oos"]
    val_ret = {str(r.strategy_key): _daily_returns(store, str(r.run_id)) for r in val.itertuples()}
    n_trials = len(set(latest["strategy_key"])) + sum(
        max(grid_trials(store, k) - 1, 0) for k in set(latest["strategy_key"])
    )
    pbo_val: float | None = None
    trial_sharpes: np.ndarray | None = None
    if val_ret:
        mat = pd.DataFrame(val_ret).dropna()
        if len(mat.columns) > 1 and len(mat) > 1:
            trial_sharpes = np.array([sharpe_of(mat[c].to_numpy()) for c in mat.columns])
        if len(mat) >= cfg.pbo_blocks * 2:
            pbo_val = pbo(mat.to_numpy(), cfg.pbo_blocks).pbo
    out: dict[str, dict[str, Any]] = {}
    for r in oos.itertuples():
        rid = str(r.run_id)
        ret = _daily_returns(store, rid).to_numpy()
        ci = bootstrap_ci(ret, periods, n_boot=cfg.bootstrap_n, mean_block=cfg.block)
        dsr = deflated_sharpe(ret, n_trials, trial_sharpes) if len(ret) >= 3 else None
        lo = ci["sharpe_lo"] if np.isfinite(ci["sharpe_lo"]) else None
        badge = trust_badge(
            dsr=dsr, pbo_value=pbo_val, n_trades=int(str(r.n_trades)), ci_low=lo,
            dsr_min=cfg.dsr_min, pbo_max=cfg.pbo_max,
        )  # fmt: skip
        row = {
            "run_id": rid, "strategy_key": str(r.strategy_key),
            "ci_low": lo, "ci_high": ci["sharpe_hi"] if np.isfinite(ci["sharpe_hi"]) else None,
            "cagr_ci_low": ci["cagr_lo"] if np.isfinite(ci["cagr_lo"]) else None,
            "cagr_ci_high": ci["cagr_hi"] if np.isfinite(ci["cagr_hi"]) else None,
            "dsr": dsr, "pbo": pbo_val, "n_trials": n_trials, "badge": badge["badge"],
            "badge_reasons": badge["reasons"],
        }  # fmt: skip
        out[rid] = row
        if persist:
            store.execute("DELETE FROM stat_checks WHERE run_id=?", [rid])
            store.execute(
                "INSERT INTO stat_checks VALUES (?,?,?,?,?,?,?,?)",
                [rid, str(r.strategy_key), row["ci_low"], row["ci_high"], dsr, pbo_val, n_trials,
                 badge["badge"]],
            )  # fmt: skip
    return out
