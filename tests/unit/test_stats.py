"""Bootstrap intervals, Deflated Sharpe, PBO, trust badge, robustness grid (spec 6.5)."""

from __future__ import annotations

import numpy as np
import pytest

from yourtradinghelp.backtest.robustness import parse_grid, smoothness, sweep
from yourtradinghelp.backtest.stats import (
    bootstrap_ci,
    deflated_sharpe,
    expected_max_sharpe,
    pbo,
    sharpe_of,
    trust_badge,
)


def noise(n: int, seed: int, mu: float = 0.0, sd: float = 0.01) -> np.ndarray:
    return np.random.default_rng(seed).normal(mu, sd, n)


def test_bootstrap_interval_is_seeded_and_brackets_the_estimate() -> None:
    r = noise(756, 1, mu=0.0008)
    a = bootstrap_ci(r, 252, seed=7)
    assert a == bootstrap_ci(r, 252, seed=7)
    assert a["sharpe_lo"] < sharpe_of(r, 252) < a["sharpe_hi"]
    assert a["cagr_lo"] < a["cagr_hi"] and a["sharpe_se"] > 0


def test_bootstrap_interval_excludes_zero_for_a_strong_edge_and_not_for_noise() -> None:
    strong = noise(1000, 2, mu=0.003, sd=0.01)
    assert bootstrap_ci(strong, 252)["sharpe_lo"] > 0
    weak = noise(500, 3)
    ci = bootstrap_ci(weak, 252)
    assert ci["sharpe_lo"] < 0 < ci["sharpe_hi"]
    assert np.isnan(bootstrap_ci(weak[:10], 252)["sharpe_lo"])  # too short


def test_bootstrap_interval_is_wider_for_autocorrelated_returns_than_iid_resampling() -> None:
    # a block bootstrap keeps runs together, so persistent returns widen the interval
    rng = np.random.default_rng(4)
    e = rng.normal(0, 0.01, 800)
    ar = np.zeros(800)
    for i in range(1, 800):
        ar[i] = 0.8 * ar[i - 1] + e[i]
    w_ar = bootstrap_ci(ar, 252, seed=1)
    w_iid = bootstrap_ci(rng.permutation(ar), 252, seed=1)
    assert (w_ar["sharpe_hi"] - w_ar["sharpe_lo"]) > (w_iid["sharpe_hi"] - w_iid["sharpe_lo"])


def test_expected_max_sharpe_grows_with_trials() -> None:
    v = 1.0 / 500
    vals = [expected_max_sharpe(n, v) for n in (1, 2, 10, 100, 1000)]
    assert vals[0] == 0.0 and vals == sorted(vals)


def test_deflated_sharpe_falls_with_the_number_of_trials() -> None:
    r = noise(1000, 5, mu=0.0006)
    one = deflated_sharpe(r, 1)
    many = deflated_sharpe(r, 500)
    assert one > many and 0.0 <= many <= 1.0
    assert deflated_sharpe(noise(1000, 6, mu=0.004), 50) > 0.95  # a strong edge survives 50 trials
    assert deflated_sharpe(np.zeros(100), 5) == 0.0


def test_deflated_sharpe_uses_the_spread_of_trial_sharpes_when_given() -> None:
    r = noise(800, 7, mu=0.0007)
    wide = np.random.default_rng(8).normal(0, 0.2, 40)
    narrow = np.random.default_rng(8).normal(0, 0.01, 40)
    assert deflated_sharpe(r, 40, narrow) > deflated_sharpe(r, 40, wide)


def test_pbo_is_undefined_below_ten_configurations() -> None:
    assert pbo(np.random.default_rng(9).normal(size=(640, 9))).pbo is None


def test_pbo_is_near_one_half_for_noise_and_low_when_one_config_has_a_real_edge() -> None:
    rng = np.random.default_rng(10)
    m = rng.normal(0, 0.01, size=(1280, 20))
    res = pbo(m)
    assert res.n_splits == 12870 and res.pbo is not None
    # one noise sample is a wide draw (the splits overlap); the average over samples is 1/2
    draws = [
        pbo(np.random.default_rng(100 + s).normal(0, 0.01, size=(640, 20)), blocks=8).pbo
        for s in range(60)
    ]
    assert 0.35 < float(np.mean([d for d in draws if d is not None])) < 0.65
    m2 = m.copy()
    m2[:, 3] += 0.002  # a persistent edge in one configuration
    assert pbo(m2).pbo is not None and pbo(m2).pbo < 0.1  # type: ignore[operator]


def test_trust_badge_needs_every_check() -> None:
    ok = {"dsr": 0.97, "pbo_value": 0.2, "n_trades": 80, "ci_low": 0.3}
    assert trust_badge(**ok)["badge"] == "robust"
    assert trust_badge(**{**ok, "n_trades": 29})["badge"] == "insufficient evidence"
    for bad in ({"dsr": 0.9}, {"pbo_value": 0.6}, {"pbo_value": None}, {"ci_low": -0.1}):
        b = trust_badge(**{**ok, **bad})
        assert b["badge"] == "not robust" and b["reasons"]


def test_random_walk_strategies_get_the_robust_badge_at_most_5_percent() -> None:
    """Spec exit criterion: pure-noise strategies, each the best of 12 tested configurations,
    judged with the leaderboard's checks (DSR with the trial count, PBO, interval, trades)."""
    robust = 0
    n = 200  # spec 11.2.1: 200 random-walk universes
    for s in range(n):
        rng = np.random.default_rng(1000 + s)
        m = rng.normal(0, 0.01, size=(960, 12))  # validation-slice returns of 12 configs
        res = pbo(m, blocks=8)
        best = int(np.argmax([sharpe_of(m[:, k]) for k in range(12)]))
        oos = rng.normal(0, 0.01, 504)  # the frozen configuration's out-of-sample returns
        ci = bootstrap_ci(oos, 252, n_boot=300, seed=s)
        trials = np.array([sharpe_of(m[:, k]) for k in range(12)])
        dsr = deflated_sharpe(oos, 12, trials)
        b = trust_badge(dsr=dsr, pbo_value=res.pbo, n_trades=60, ci_low=ci["sharpe_lo"])
        robust += b["badge"] == "robust"
        assert best >= 0
    assert robust / n <= 0.05


def test_parse_grid() -> None:
    g = parse_grid("fast=10:40:5,slow=30:120:10")
    assert g["fast"] == [10, 15, 20, 25, 30, 35, 40] and g["slow"][0] == 30 and g["slow"][-1] == 120
    with pytest.raises(ValueError):
        parse_grid("fast=10:40:5")
    with pytest.raises(ValueError):
        parse_grid("a=1:2,b=1:2:1")


def test_smoothness_and_spike_flag() -> None:
    smooth = np.add.outer(np.linspace(0, 0.1, 5), np.linspace(0, 0.1, 5)) + 1.0
    assert smoothness(smooth, (2, 2), 0.2) == 1.0
    spike = np.ones((5, 5))
    spike[2, 2] = 3.0
    assert smoothness(spike, (2, 2), 0.2) == 0.0
    assert smoothness(spike, (0, 0), 0.2) == 1.0  # the corner has 3 neighbours, all alike


def test_sweep_flags_a_lucky_spike_and_collects_returns_for_pbo() -> None:
    rng = np.random.default_rng(11)
    base = {(a, b): rng.normal(0, 0.01, 400) for a in range(5) for b in range(5)}
    base[(2, 2)] = rng.normal(0.004, 0.01, 400)  # one cell stands out from its neighbours
    grid = {"a": [0, 1, 2, 3, 4], "b": [0, 1, 2, 3, 4]}
    res = sweep(lambda p: base[(int(p["a"]), int(p["b"]))], grid, {"a": 2, "b": 2}, 252)
    assert res.chosen == (2, 2) and res.n_cells == 25
    assert res.spike and res.smoothness < 0.5
    assert res.returns.shape == (400, 25)
    assert res.to_json()["spike"] is True


def test_expected_max_sharpe_matches_a_monte_carlo_of_the_best_trial() -> None:
    """Independent check of the SR0 formula (Bailey and Lopez de Prado): the expected maximum of
    N standard normal Sharpe estimates, simulated."""
    rng = np.random.default_rng(0)
    for n in (10, 100, 1000):
        simulated = rng.standard_normal((5000, n)).max(axis=1).mean()
        assert abs(expected_max_sharpe(n, 1.0) / simulated - 1) < 0.03


def test_deflated_sharpe_rarely_passes_the_best_of_pure_noise() -> None:
    """Under the null (every trial is noise) the best trial's DSR is a conservative probability:
    it clears 0.95 at most about 5% of the time and is centred near 0.5."""
    rng = np.random.default_rng(1)
    n, t, sims = 20, 500, 200
    d = []
    for _ in range(sims):
        r = rng.normal(0, 0.01, (t, n))
        sh = r.mean(axis=0) / r.std(axis=0, ddof=1)
        best = int(np.argmax(sh))
        d.append(deflated_sharpe(r[:, best], n, sh))
    arr = np.array(d)
    assert (arr > 0.95).mean() <= 0.05
    assert 0.3 < (arr > 0.5).mean() < 0.7
