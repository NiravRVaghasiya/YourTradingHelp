"""Strategy 34: `pairs_coint@60` (spec 6.3, 6.3.3). Two legs, so it has its own runner.

Screen (training window only, the last 252 bars before each walk-forward block):
  * Engle-Granger: OLS of log(A) on log(B), ADF on the residual, 5% critical value of
    MacKinnon (2010) for 2 variables with a constant -> `coint_p < 0.05`
  * ADF on the spread with the screen's beta (MacKinnon, 1 variable with a constant)
  * half-life of the spread's mean reversion between 3 and 60 bars (AR(1) on the spread)
  * correlation of daily returns above 0.5
Hedge ratio: rolling OLS over `lookback` (60) bars, or a Kalman filter (`hedge: kalman`); both use
bars <= t only. Spread `log(A) - beta*log(B)`, z-score over `lookback`.
Rules: z < -2 long the spread (long A, short beta*B); z > +2 short the spread; exit when |z| < 0.5;
stop when |z| > 4 or after 3x the half-life. Confidence `min(1, |z|/3)`.
A pair that fails the screen at a block start closes at the next open and is suspended for that
block. Costs: both legs pay fees and slippage, the short leg pays its borrow or swap (6.6.1).

p-values: statsmodels is not a dependency, so the ADF statistic is compared with MacKinnon's
response-surface critical values (1%, 5%, 10%) and the p-value is interpolated between them on a
log scale (exact inside [0.01, 0.10], clipped outside). Only "p < 0.05" drives a decision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from yourtradinghelp.backtest.costs import EquityCosts
from yourtradinghelp.backtest.metrics import compute_metrics
from yourtradinghelp.backtest.walkforward import make_blocks
from yourtradinghelp.core.schemas import Trade

SCREEN_BARS = 252
ENTRY_Z, EXIT_Z, STOP_Z, HL_MULT = 2.0, 0.5, 4.0, 3.0
# MacKinnon (2010), constant, no trend: (tau_inf, b1, b2) for 1%, 5%, 10%
MACKINNON = {
    1: ((-3.43035, -6.5393, -16.786), (-2.86154, -2.8903, -4.234), (-2.56677, -1.5384, -2.809)),
    2: ((-3.89644, -10.9519, -22.527), (-3.33613, -6.1101, -6.823), (-3.04445, -4.2412, -2.720)),
}  # fmt: skip
LEVELS = (0.01, 0.05, 0.10)


def adf_tau(x: np.ndarray, lags: int = 1) -> float:
    """ADF t-statistic with a constant: dx_t = a + g*x_{t-1} + sum b_i dx_{t-i} + e."""
    x = np.asarray(x, dtype=float)
    dx = np.diff(x)
    n = len(dx) - lags
    if n < 10:
        return float("nan")
    y = dx[lags:]
    cols = [np.ones(n), x[lags:-1]]
    for i in range(1, lags + 1):
        cols.append(dx[lags - i : -i])
    xm = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(xm, y, rcond=None)
    resid = y - xm @ beta
    dof = n - xm.shape[1]
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.inv(xm.T @ xm)
    return float(beta[1] / math.sqrt(cov[1, 1]))


def critical_values(n_vars: int, t: int) -> tuple[float, float, float]:
    return tuple(a + b / t + c / t**2 for a, b, c in MACKINNON[n_vars])  # type: ignore[return-value]


def approx_p(tau: float, n_vars: int, t: int) -> float:
    """Approximate p-value from the critical values (log-linear between 1%, 5%, 10%)."""
    if not math.isfinite(tau):
        return 1.0
    cv = critical_values(n_vars, t)
    if tau <= cv[0]:
        return 0.01
    if tau >= cv[2]:
        return 0.10 if tau < cv[2] + 0.5 else 0.5  # clipped: "not significant at 10%"
    i = 0 if tau <= cv[1] else 1
    w = (tau - cv[i]) / (cv[i + 1] - cv[i])
    return float(
        math.exp(math.log(LEVELS[i]) + w * (math.log(LEVELS[i + 1]) - math.log(LEVELS[i])))
    )


def half_life(spread: np.ndarray) -> float:
    s = np.asarray(spread, dtype=float)
    lag, d = s[:-1], np.diff(s)
    xm = np.column_stack([np.ones(len(lag)), lag])
    (_, b), *_ = np.linalg.lstsq(xm, d, rcond=None)
    return float(-math.log(2) / math.log(1 + b)) if -1 < b < 0 else float("inf")


@dataclass(frozen=True)
class Screen:
    beta: float
    coint_tau: float
    coint_p: float
    adf_p: float
    half_life: float
    corr: float
    passed: bool

    def as_dict(self) -> dict[str, float | bool]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def screen(
    la: np.ndarray, lb: np.ndarray, *, p_max: float = 0.05, hl: tuple[float, float] = (3, 60)
) -> Screen:
    """The 6.3.3 screen on log prices of one training window."""
    la, lb = np.asarray(la, float), np.asarray(lb, float)
    xm = np.column_stack([np.ones(len(lb)), lb])
    (c0, beta), *_ = np.linalg.lstsq(xm, la, rcond=None)
    resid = la - c0 - beta * lb
    t = len(la)
    tau = adf_tau(resid)
    cp = approx_p(tau, 2, t)
    spread = la - beta * lb
    ap = approx_p(adf_tau(spread), 1, t)
    h = half_life(spread)
    ra, rb = np.diff(la), np.diff(lb)
    corr = float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else 0.0
    ok = cp < p_max and ap < p_max and hl[0] <= h <= hl[1] and corr > 0.5
    return Screen(float(beta), tau, cp, ap, h, corr, bool(ok))


def rolling_ols_beta(la: np.ndarray, lb: np.ndarray, n: int) -> np.ndarray:
    """beta_t from bars t-n+1..t (NaN before n bars)."""
    a, b = pd.Series(la), pd.Series(lb)
    cov = a.rolling(n).cov(b)
    var = b.rolling(n).var()
    return (cov / var).to_numpy()


def kalman_beta(la: np.ndarray, lb: np.ndarray, delta: float = 1e-4, r: float = 1e-3) -> np.ndarray:
    """Time-varying [alpha, beta] by a Kalman filter (random-walk state); beta_t uses bars <= t."""
    n = len(la)
    th = np.zeros(2)
    p = np.eye(2)
    q = delta / (1 - delta) * np.eye(2)
    out = np.empty(n)
    for t in range(n):
        p = p + q
        h = np.array([1.0, lb[t]])
        e = la[t] - h @ th
        s = h @ p @ h + r
        k = p @ h / s
        th = th + k * e
        p = p - np.outer(k, h) @ p
        out[t] = th[1]
    return out


@dataclass
class PairResult:
    a: str
    b: str
    z: np.ndarray
    beta: np.ndarray
    state: np.ndarray  # +1 long spread, -1 short spread, 0 flat, per bar (decision at the close)
    screens: list[dict[str, Any]]
    trades: list[Trade]
    equity: pd.DataFrame
    metrics: dict[str, float]
    n_trials: int = 1
    extras: dict[str, Any] = field(default_factory=dict)


def pair_signals(
    ca: pd.Series,
    cb: pd.Series,
    *,
    lookback: int = 60,
    hedge: str = "ols",
    min_train: int = SCREEN_BARS,
    test_block: int = 21,
    p_max: float = 0.05,
    hl: tuple[float, float] = (3, 60),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """(state, z, beta, screens). The screen runs on the 252 bars before each block (training
    data only); a block whose screen fails is suspended (state 0)."""
    la, lb = np.log(ca.to_numpy(float)), np.log(cb.to_numpy(float))
    n = len(la)
    beta = rolling_ols_beta(la, lb, lookback) if hedge == "ols" else kalman_beta(la, lb)
    spread = la - beta * lb
    sp = pd.Series(spread)
    z = ((sp - sp.rolling(lookback).mean()) / sp.rolling(lookback).std()).to_numpy()
    state = np.zeros(n)
    screens: list[dict[str, Any]] = []
    blocks = make_blocks(n, min_train=max(min_train, SCREEN_BARS), test_block=test_block)
    cur, age = 0.0, 0
    for blk in blocks:
        lo = max(0, blk.train_end - SCREEN_BARS)
        sc = screen(la[lo : blk.train_end], lb[lo : blk.train_end], p_max=p_max, hl=hl)
        screens.append({"ts_index": blk.test_start, **sc.as_dict()})
        max_age = int(math.ceil(HL_MULT * sc.half_life)) if math.isfinite(sc.half_life) else 0
        for t in range(blk.test_start, blk.test_end):
            zt = z[t]
            if not sc.passed or not np.isfinite(zt):
                cur, age = 0.0, 0  # pair break: flat at the next open, suspended this block
            elif cur == 0.0:
                if zt < -ENTRY_Z:
                    cur, age = 1.0, 0
                elif zt > ENTRY_Z:
                    cur, age = -1.0, 0
            else:
                age += 1
                if abs(zt) < EXIT_Z or abs(zt) > STOP_Z or age > max_age:
                    cur, age = 0.0, 0
            state[t] = cur
    return state, z, beta, screens


def run_pair_backtest(
    bars_a: pd.DataFrame,
    bars_b: pd.DataFrame,
    costs_a: EquityCosts,
    costs_b: EquityCosts,
    *,
    a: str,
    b: str,
    lookback: int = 60,
    hedge: str = "ols",
    min_train: int = SCREEN_BARS,
    test_block: int = 21,
    initial_equity: float = 100_000.0,
    gross: float = 1.0,
    periods_per_year: int = 252,
    p_max: float = 0.05,
    hl: tuple[float, float] = (3, 60),
) -> PairResult:
    """Decide at the close of t, fill both legs at the open of t+1. Gross notional of the two legs
    = `gross` x equity at the decision, split 1 : |beta|. Each leg pays its fee and slippage; the
    short leg pays borrow/swap via its cost model (`side=-1`), one day of carry per bar."""
    idx = bars_a.index.intersection(bars_b.index)
    A, B = bars_a.loc[idx], bars_b.loc[idx]
    state, z, beta, screens = pair_signals(
        A["close"], B["close"], lookback=lookback, hedge=hedge, min_train=min_train,
        test_block=test_block, p_max=p_max, hl=hl,
    )  # fmt: skip
    oa, ob = A["open"].to_numpy(float), B["open"].to_numpy(float)
    ca, cb = A["close"].to_numpy(float), B["close"].to_numpy(float)
    n = len(idx)
    cash = initial_equity
    qa = qb = 0.0  # signed quantities
    pos = 0.0
    eq = np.empty(n)
    trades: list[Trade] = []
    open_legs: list[dict[str, Any]] = []
    traded = 0.0
    pair_pnls: list[float] = []
    day = 365.0 / periods_per_year
    pid = f"{a}/{b}"

    def fill(cost: EquityCosts, raw: float, q: float) -> tuple[float, float]:
        px = cost.buy_price(raw) if q > 0 else cost.sell_price(raw)
        return px, cost.fee(abs(q) * px)

    for t in range(n):
        if t > 0 and state[t - 1] != pos:
            want = state[t - 1]
            if pos != 0.0:  # close both legs
                pair_pnls.append(0.0)
                for leg in open_legs:
                    cost, raw = (costs_a, oa[t]) if leg["sym"] == a else (costs_b, ob[t])
                    px, fee = fill(cost, raw, -leg["q"])
                    cash += leg["q"] * px - fee
                    traded += abs(leg["q"]) * px
                    pnl = leg["q"] * (px - leg["px"]) - leg["fee"] - fee - leg["carry"]
                    pair_pnls[-1] += pnl
                    trades.append(Trade(
                        symbol=leg["sym"], strategy_key="pairs_coint", pair_id=pid, entry_ts=leg["ts"],
                        entry_px=leg["px"], exit_ts=idx[t], exit_px=px, side="LONG" if leg["q"] > 0 else "SHORT",
                        qty=abs(leg["q"]), fees=leg["fee"] + fee + leg["carry"], slippage=0.0, pnl=pnl,
                        exit_reason="signal",
                    ))  # fmt: skip
                open_legs, qa, qb = [], 0.0, 0.0
            if want != 0.0 and np.isfinite(beta[t - 1]) and beta[t - 1] > 0:
                e0 = cash  # flat: equity is cash
                bt = float(beta[t - 1])
                na, nb = gross * e0 / (1 + bt), gross * e0 * bt / (1 + bt)
                qa, qb = want * na / oa[t], -want * nb / ob[t]
                for sym, cost, raw, q in ((a, costs_a, oa[t], qa), (b, costs_b, ob[t], qb)):
                    px, fee = fill(cost, raw, q)
                    cash -= q * px + fee
                    traded += abs(q) * px
                    open_legs.append(
                        {"sym": sym, "q": q, "px": px, "fee": fee, "ts": idx[t], "carry": 0.0}
                    )
                pos = want
            else:
                pos = 0.0
        for leg in open_legs:
            if leg["q"] < 0:
                cost, px = (costs_a, ca[t]) if leg["sym"] == a else (costs_b, cb[t])
                ts = idx[t].to_pydatetime()
                c = cost.holding_cost(ts, ts + pd.Timedelta(days=1), abs(leg["q"]), px, -1, day)
                cash -= c
                leg["carry"] += c
        eq[t] = cash + qa * ca[t] + qb * cb[t]
    first = min(max(min_train, SCREEN_BARS), n - 1)
    m = compute_metrics(
        eq[first:], float(eq[first - 1]) if first > 0 else initial_equity, periods_per_year,
        trade_pnls=pair_pnls,
        in_position=state[first:] != 0, traded_notional=traded,
    )  # fmt: skip
    equity = pd.DataFrame({"ts": idx, "equity": eq})
    return PairResult(a, b, z, beta, state, screens, trades, equity, m)
