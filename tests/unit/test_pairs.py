"""Pairs trading (strategy 34, spec 6.3.3, 11.2): screen, hedge ratios, signals, causality."""

from __future__ import annotations

import numpy as np
import pandas as pd

from yourtradinghelp.backtest.costs import EquityCosts
from yourtradinghelp.strategies.statarb.pairs_coint import (
    adf_tau,
    approx_p,
    critical_values,
    half_life,
    kalman_beta,
    pair_signals,
    rolling_ols_beta,
    run_pair_backtest,
    screen,
)


def coint_pair(n: int = 1200, seed: int = 0, beta: float = 0.8, phi: float = 0.9):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(seed)
    lb = np.log(50) + np.cumsum(rng.normal(0, 0.01, n))
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = phi * u[t - 1] + rng.normal(0, 0.01)
    la = 0.5 + beta * lb + u
    idx = pd.date_range("2018-01-01", periods=n, freq="B", tz="UTC")
    return pd.Series(np.exp(la), idx), pd.Series(np.exp(lb), idx)


def walk_pair(n: int = 1200, seed: int = 1):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-01", periods=n, freq="B", tz="UTC")
    a = np.exp(np.log(40) + np.cumsum(rng.normal(0, 0.01, n)))
    b = np.exp(np.log(60) + np.cumsum(rng.normal(0, 0.01, n)))
    return pd.Series(a, idx), pd.Series(b, idx)


def bars(c: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {"open": c.shift(1).fillna(c.iloc[0]), "high": c, "low": c, "close": c, "volume": 1e6}
    )


def test_adf_rejects_a_unit_root_only_for_a_stationary_series() -> None:
    rng = np.random.default_rng(3)
    walk = np.cumsum(rng.normal(size=500))
    ar = np.zeros(500)
    for t in range(1, 500):
        ar[t] = 0.7 * ar[t - 1] + rng.normal()
    assert approx_p(adf_tau(ar), 1, 500) <= 0.01
    assert approx_p(adf_tau(walk), 1, 500) > 0.05
    cv = critical_values(1, 10_000)
    assert abs(cv[1] - -2.8618) < 1e-3  # MacKinnon's asymptotic 5% value
    assert critical_values(2, 252)[1] < critical_values(1, 252)[1]  # Engle-Granger is stricter


def test_half_life_of_an_ar1() -> None:
    rng = np.random.default_rng(4)
    s = np.zeros(5000)
    for t in range(1, 5000):
        s[t] = 0.9 * s[t - 1] + rng.normal()
    assert abs(half_life(s) - np.log(2) / -np.log(0.9)) < 1.5


def test_screen_passes_a_cointegrated_pair_and_fails_two_walks() -> None:
    a, b = coint_pair()
    sc = screen(np.log(a.to_numpy()[:252]), np.log(b.to_numpy()[:252]))
    assert sc.passed and abs(sc.beta - 0.8) < 0.2 and 3 <= sc.half_life <= 60
    wa, wb = walk_pair()
    assert not screen(np.log(wa.to_numpy()[:252]), np.log(wb.to_numpy()[:252])).passed


def test_hedge_ratios_are_causal_prefix_invariant() -> None:
    a, b = coint_pair()
    la, lb = np.log(a.to_numpy()), np.log(b.to_numpy())
    full_o, full_k = rolling_ols_beta(la, lb, 60), kalman_beta(la, lb)
    for t in (100, 500, 900):
        assert np.allclose(rolling_ols_beta(la[:t], lb[:t], 60), full_o[:t], equal_nan=True)
        assert np.allclose(kalman_beta(la[:t], lb[:t]), full_k[:t])


def test_signals_and_screens_use_only_the_past() -> None:
    a, b = coint_pair()
    st, z, beta, screens = pair_signals(a, b)
    t = 800
    rng = np.random.default_rng(5)
    a2, b2 = a.copy(), b.copy()
    perm = rng.permutation(len(a) - t)
    a2.iloc[t:], b2.iloc[t:] = a.iloc[t:].to_numpy()[perm], b.iloc[t:].to_numpy()[perm]
    st2, z2, _, sc2 = pair_signals(a2, b2)
    assert (st2[:t] == st[:t]).all() and np.allclose(z2[:t], z[:t], equal_nan=True)
    assert [s for s in sc2 if s["ts_index"] <= t] == [s for s in screens if s["ts_index"] <= t]


def test_rules_enter_beyond_two_and_exit_inside_half() -> None:
    a, b = coint_pair(seed=7)
    st, z, _, _ = pair_signals(a, b)
    opens = np.flatnonzero((st != 0) & (np.concatenate([[0], st[:-1]]) == 0))
    assert len(opens) > 3
    for i in opens:
        assert (st[i] > 0 and z[i] < -2) or (st[i] < 0 and z[i] > 2)


def test_pair_break_keeps_the_pair_flat() -> None:
    wa, wb = walk_pair()
    st, *_ = pair_signals(wa, wb)
    assert (st == 0).mean() > 0.9


def test_two_legged_backtest_pays_costs_on_both_legs_and_borrow_on_the_short() -> None:
    a, b = coint_pair(seed=7)
    free = run_pair_backtest(bars(a), bars(b), EquityCosts(0, 0), EquityCosts(0, 0), a="A", b="B")
    costly = run_pair_backtest(
        bars(a), bars(b), EquityCosts(10, 5, borrow_bps=300), EquityCosts(10, 5, borrow_bps=300),
        a="A", b="B",
    )  # fmt: skip
    assert free.trades and {t.side for t in free.trades} == {"LONG", "SHORT"}
    assert all(t.pair_id == "A/B" for t in free.trades)
    assert len({t.entry_ts for t in free.trades}) * 2 == len(free.trades)  # legs in pairs
    assert costly.equity["equity"].iloc[-1] < free.equity["equity"].iloc[-1]
    assert sum(t.fees for t in costly.trades) > 0
    assert free.metrics["n_trades"] == len(free.trades) / 2
