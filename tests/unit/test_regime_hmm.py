"""HMM regime detector (spec 6.4, 11.2): causality, label rule, matching, hysteresis."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.helpers import make_trend_bars
from yourtradinghelp.ensemble.regime_hmm import (
    LABELS,
    detect_regime_hmm,
    fit_hmm,
    hysteresis,
    label_states,
    match_states,
    state_params,
)

BARS = make_trend_bars().set_index("ts", drop=False)


def regimes_data(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parts = [
        rng.normal(0.002, 0.005, 300),
        rng.normal(-0.002, 0.02, 300),
        rng.normal(0, 0.008, 300),
    ]
    return np.concatenate(parts)


def test_label_rule_is_invariant_to_state_order_and_never_trend_up_in_a_bear_fit() -> None:
    params = np.array([[0.003, 0.01], [-0.003, 0.012], [0.0, 0.03], [0.0001, 0.009]])
    lab = label_states(params)
    assert lab == ["TREND_UP", "TREND_DOWN", "HIGH_VOL", "RANGE"]
    for perm in ([3, 2, 1, 0], [1, 3, 0, 2]):
        p = np.array(perm)
        assert label_states(params[p]) == [lab[i] for i in perm]
    bear = np.array([[-0.003, 0.01], [-0.002, 0.012], [-0.001, 0.03], [-0.0015, 0.009]])
    assert "TREND_UP" not in label_states(bear)
    flat = np.array([[0.0, 0.01], [0.00001, 0.011], [0.0, 0.03], [-0.00001, 0.009]])
    assert label_states(flat).count("RANGE") == 3  # several RANGE states are allowed


def test_matching_a_refit_of_the_same_data_returns_the_identity() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(600, 4))
    m = fit_hmm(x, 4, seed=3)
    p = state_params(m, np.zeros(4), np.ones(4))
    assert (match_states(p, p) == np.arange(4)).all()
    perm = np.array([2, 0, 3, 1])
    assert (p[perm][match_states(p, p[perm])] == p).all()


def test_fit_finds_low_and_high_volatility_states() -> None:
    r = regimes_data()
    x = np.column_stack(
        [r, np.abs(r), np.zeros_like(r) + np.random.default_rng(2).normal(0, 1, len(r)), r]
    )
    mu, sd = x.mean(axis=0), x.std(axis=0)
    m = fit_hmm((x - mu) / sd, 4, seed=0)
    params = state_params(m, mu, sd)
    assert params[:, 1].max() > 2 * params[:, 1].min()


def test_hysteresis_needs_two_bars_above_the_threshold() -> None:
    rows = [
        {"TREND_UP": 0.1, "TREND_DOWN": 0.1, "RANGE": 0.7, "HIGH_VOL": 0.1},
        {"TREND_UP": 0.7, "TREND_DOWN": 0.1, "RANGE": 0.1, "HIGH_VOL": 0.1},
        {"TREND_UP": 0.1, "TREND_DOWN": 0.1, "RANGE": 0.7, "HIGH_VOL": 0.1},
        {"TREND_UP": 0.7, "TREND_DOWN": 0.1, "RANGE": 0.1, "HIGH_VOL": 0.1},
        {"TREND_UP": 0.8, "TREND_DOWN": 0.1, "RANGE": 0.05, "HIGH_VOL": 0.05},
    ]
    lab = hysteresis(pd.DataFrame(rows)[list(LABELS)])
    assert list(lab) == ["RANGE", "RANGE", "RANGE", "RANGE", "TREND_UP"]


def test_hmm_labels_pass_the_prefix_test() -> None:
    bars = BARS.iloc[:900]
    full, probs = detect_regime_hmm(bars, refit_every=126)
    assert set(full.unique()) <= set(LABELS)
    assert np.allclose(probs.sum(axis=1), 1.0)
    for t in (400, 600, 899):
        part, pp = detect_regime_hmm(bars.iloc[:t], refit_every=126)
        assert part.iloc[-1] == full.iloc[t - 1]
        assert np.allclose(pp.iloc[-1].to_numpy(), probs.iloc[t - 1].to_numpy())


def test_shuffling_the_future_changes_no_past_label() -> None:
    bars = BARS.iloc[:800].copy()
    full, _ = detect_regime_hmm(bars, refit_every=126)
    t = 500
    rng = np.random.default_rng(4)
    shuf = bars.copy()
    cols = ["open", "high", "low", "close", "volume"]
    shuf.loc[shuf.index[t:], cols] = bars[cols].iloc[t:].to_numpy()[rng.permutation(len(bars) - t)]
    out, _ = detect_regime_hmm(shuf, refit_every=126)
    assert (out.iloc[:t] == full.iloc[:t]).all()
