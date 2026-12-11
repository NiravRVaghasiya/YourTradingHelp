"""Portfolio allocator (spec 6.6.2, 11.2.1): caps, vol targeting, turnover, risk parity."""

from __future__ import annotations

import numpy as np
import pytest

from yourtradinghelp.portfolio.allocator import (
    Candidate,
    PortfolioCfgView,
    allocate,
    apply_turnover,
    clusters_of,
    ledoit_wolf,
    risk_contributions,
    risk_parity,
)


def returns(n: int, cov: np.ndarray, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).multivariate_normal(np.zeros(len(cov)), cov, size=n)


def block_cov(k: int, per: int, rho_in: float, vol: float = 0.01) -> np.ndarray:
    n = k * per
    c = np.full((n, n), 0.05)
    for g in range(k):
        c[g * per : (g + 1) * per, g * per : (g + 1) * per] = rho_in
    np.fill_diagonal(c, 1.0)
    return c * vol * vol


def test_risk_parity_equalises_risk_contributions() -> None:
    cov = np.diag([0.01, 0.04, 0.09]) * 1e-2
    cov[0, 1] = cov[1, 0] = 0.3 * np.sqrt(cov[0, 0] * cov[1, 1])
    w = risk_parity(cov)
    rc = risk_contributions(w, cov)
    assert np.allclose(rc, 1 / 3, atol=1e-6) and abs(w.sum() - 1) < 1e-12


def test_ledoit_wolf_is_between_identity_and_sample() -> None:
    x = returns(60, block_cov(2, 3, 0.8), 1)
    lw = ledoit_wolf(x)
    assert np.all(np.linalg.eigvalsh(lw) > 0)
    s = np.cov(x.T, bias=True)
    assert np.abs(lw - np.diag(np.diag(lw))).sum() <= np.abs(s - np.diag(np.diag(s))).sum()


def test_clusters_cut_at_rho_07() -> None:
    corr = np.array([[1, 0.9, 0.1], [0.9, 1, 0.2], [0.1, 0.2, 1.0]])
    assert sorted(map(sorted, clusters_of(corr))) == [[0, 1], [2]]


@pytest.mark.parametrize("alloc", ["equal", "inverse_vol", "risk_parity"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_every_cap_holds(alloc: str, seed: int) -> None:
    cov = block_cov(2, 4, 0.9, 0.012)
    x = returns(120, cov, seed)
    rng = np.random.default_rng(seed)
    cands = [
        Candidate(
            f"S{i}",
            int(rng.choice([1, -1])),
            float(rng.uniform(0.3, 1)),
            float(rng.uniform(0.05, 0.3)),
        )
        for i in range(8)
    ]
    pc = PortfolioCfgView(allocation=alloc, target_vol=0.5, max_gross=1.0, max_net=0.3,
                          sectors={f"S{i}": "A" if i < 3 else "B" for i in range(8)})  # fmt: skip
    p = allocate(cands, x, np.full(8, 0.2), pc)
    w = p.weights
    assert sum(abs(v) for v in w.values()) <= 1.0 + 1e-9
    assert abs(sum(w.values())) <= 0.3 + 1e-9
    for cd in cands:
        assert abs(w[cd.symbol]) <= min(cd.ceiling, 0.20) + 1e-9
        assert np.sign(w[cd.symbol]) in (0, cd.side)
    for g in p.clusters:
        assert sum(abs(w[s]) for s in g) <= 0.40 + 1e-9
    assert sum(abs(w[f"S{i}"]) for i in range(3)) <= 0.35 + 1e-9


def test_vol_targeting_hits_the_target_within_10_percent_on_a_known_covariance() -> None:
    cov = block_cov(4, 2, 0.3, 0.02)  # 8 symbols, daily vol 2%
    x = returns(5000, cov, 3)
    cands = [Candidate(f"S{i}", 1, 1.0, 0.5) for i in range(8)]
    pc = PortfolioCfgView(target_vol=0.12, max_position_pct=0.5, max_cluster_weight=1.0)
    p = allocate(cands, x, np.full(8, 0.3), pc)
    w = np.array([p.weights[f"S{i}"] for i in range(8)])
    true_vol = float(np.sqrt(w @ cov @ w) * np.sqrt(252))
    assert abs(true_vol - 0.12) / 0.12 < 0.10
    hv = allocate(cands, x, np.full(8, 0.3), pc, high_vol=True)
    assert abs(hv.est_vol - 0.06) / 0.06 < 0.10  # HIGH_VOL halves the target


def test_vol_target_never_levers_up_by_default() -> None:
    cov = np.eye(3) * 1e-8  # tiny vol: the scalar would be huge
    p = allocate([Candidate(f"S{i}", 1, 1.0, 0.2) for i in range(3)], returns(200, cov), np.full(3, 0.01),
                 PortfolioCfgView())  # fmt: skip
    assert p.scale == 1.0 and p.gross <= 0.6 + 1e-9


def test_no_trade_below_the_rebalance_threshold() -> None:
    cur = {"A": 0.10, "B": 0.20}
    out = apply_turnover(cur, {"A": 0.115, "B": 0.25, "C": 0.05}, 0.02)
    assert out == {"A": 0.10, "B": 0.25, "C": 0.05}
    assert apply_turnover(cur, {"B": 0.2}, 0.02) == {"B": 0.20}  # A left the plan: closed
