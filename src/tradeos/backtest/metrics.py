"""Metrics (spec 6.5), computed from per-bar equity returns r_t.

P (periods per year) is set by the profile: 252 stocks/ETFs/commodities, 260 FX, 365 crypto.
Daily bars only in Week 1, so no intraday-to-daily combination is needed yet.
Conventions: std uses ddof=1; zero denominators give 0.0; an unbounded profit factor is inf.
"""

from __future__ import annotations

import math

import numpy as np

METRIC_KEYS = [
    "total_return", "cagr", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar",
    "win_rate", "profit_factor", "exposure", "turnover", "n_trades", "avg_equity",
]  # fmt: skip


def compute_metrics(
    equity: np.ndarray,
    initial_equity: float,
    periods_per_year: int,
    *,
    trade_pnls: list[float],
    in_position: np.ndarray,
    traded_notional: float,
    rf_annual: np.ndarray | None = None,
) -> dict[str, float]:
    e = np.asarray(equity, dtype=float)
    n = len(e)
    if n == 0:
        raise ValueError("empty equity curve")
    p = float(periods_per_year)
    prev = np.concatenate([[initial_equity], e[:-1]])
    r = e / prev - 1.0
    total = e[-1] / initial_equity - 1.0
    cagr = (e[-1] / initial_equity) ** (p / n) - 1.0 if e[-1] > 0 else -1.0
    # risk_free: fred_dtb3 (spec 6.5): Sharpe and Sortino use returns in excess of the T-bill rate
    rx = r - (np.asarray(rf_annual, dtype=float) / p if rf_annual is not None else 0.0)
    sd = float(np.std(rx, ddof=1)) if n > 1 else 0.0
    mean = float(np.mean(rx))
    sharpe = mean / sd * math.sqrt(p) if sd > 0 else 0.0
    dd_denom = math.sqrt(float(np.mean(np.minimum(rx, 0.0) ** 2)))
    sortino = mean / dd_denom * math.sqrt(p) if dd_denom > 0 else 0.0
    peak = np.maximum.accumulate(np.concatenate([[initial_equity], e]))[1:]
    max_dd = float(np.min(e / peak - 1.0))
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0
    wins = [x for x in trade_pnls if x > 0]
    gross_loss = -sum(x for x in trade_pnls if x < 0)
    if gross_loss > 0:
        pf = sum(wins) / gross_loss
    else:
        pf = math.inf if wins else 0.0
    avg_eq = float(np.mean(e))
    years = n / p
    return {
        "total_return": float(total),
        "cagr": float(cagr),
        "ann_vol": float(np.std(r, ddof=1)) * math.sqrt(p) if n > 1 else 0.0,
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": max_dd,
        "calmar": float(calmar),
        "win_rate": len(wins) / len(trade_pnls) if trade_pnls else 0.0,
        "profit_factor": float(pf),
        "exposure": float(np.mean(in_position)) if n else 0.0,
        "turnover": traded_notional / years / avg_eq if avg_eq > 0 else 0.0,
        "n_trades": float(len(trade_pnls)),
        "avg_equity": avg_eq,
    }


def excess_vs_benchmark(strategy: dict[str, float], bench: dict[str, float]) -> dict[str, float]:
    """Strategy minus buy-and-hold: CAGR and Sharpe difference (spec 6.5)."""
    return {
        "excess_cagr": strategy["cagr"] - bench["cagr"],
        "excess_sharpe": strategy["sharpe"] - bench["sharpe"],
    }
