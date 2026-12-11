"""Regime detector and combiner (spec 6.4, 11.1, 11.2)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from tests.helpers import make_trend_bars
from yourtradinghelp.ensemble.combiner import Vote, combine_at, rolling_sharpe, votes_from_signals
from yourtradinghelp.ensemble.regime import detect_regime

BARS = make_trend_bars(end=date(2021, 12, 31)).set_index("ts", drop=False)
AFF = {"TREND_UP": 1.0, "TREND_DOWN": 1.0, "RANGE": 0.2, "HIGH_VOL": 0.5}


def vote(
    key: str,
    state: float,
    conf: float = 1.0,
    n: int = 200,
    aff: dict | None = None,
    prior: float = 1.0,
    gated: bool = False,
    noise: int = 0,
) -> Vote:  # type: ignore[type-arg]
    s = np.full(n, state)
    if noise:  # give the state some variation so correlation groups are meaningful
        rng = np.random.default_rng(noise)
        s = np.where(rng.random(n) < 0.3, -s, s)
    return Vote(key, s, np.full(n, conf), aff or AFF, prior, gated)


def test_regime_is_causal_and_uses_the_rule_order() -> None:
    r = detect_regime(BARS)
    assert set(r) <= {"TREND_UP", "TREND_DOWN", "RANGE", "HIGH_VOL"} and len(set(r)) >= 3
    for t in (400, 900, 1500, len(BARS)):
        assert detect_regime(BARS.iloc[:t]).iloc[-1] == r.iloc[t - 1]  # prefix invariance
    assert (r.iloc[:20] == "RANGE").all()  # no history: nothing triggers
    # HIGH_VOL has priority over trend
    from yourtradinghelp.ensemble.regime import SPECS
    from yourtradinghelp.features.pipeline import FeatureStore

    f = FeatureStore(BARS).frame(SPECS)
    rank = f["yz.vol"].rolling(252, min_periods=252).rank(pct=True)
    assert (r[rank >= 0.8] == "HIGH_VOL").all() and (r[rank < 0.8] != "HIGH_VOL").all()
    up = r[r == "TREND_UP"].index
    assert (f.loc[up, "close"] > f.loc[up, "sma50.sma"]).all()


def test_regime_vix_term_structure_forces_high_vol() -> None:
    vix = pd.Series(1.2, index=BARS.index)
    assert (detect_regime(BARS, vix) == "HIGH_VOL").all()
    assert (detect_regime(BARS, pd.Series(0.8, index=BARS.index)) == detect_regime(BARS)).all()


def test_unanimous_votes_give_full_score_and_even_split_holds() -> None:
    n = 100
    buys = [vote(f"b{k}", 1.0, 1.0, n) for k in range(4)]
    c = combine_at(buys, "TREND_UP", n - 1)
    assert (
        c.score == pytest.approx(1.0) and c.action == "BUY" and c.confidence == pytest.approx(1.0)
    )
    sells = [vote(f"s{k}", -1.0, 1.0, n) for k in range(4)]
    assert combine_at(sells, "TREND_UP", n - 1).action == "SELL"
    split = [vote("a", 1.0, 1.0, n), vote("b", -1.0, 1.0, n)]
    c = combine_at(split, "TREND_UP", n - 1)
    assert c.score == pytest.approx(0.0) and c.action == "HOLD" and c.confidence == 0.0


def test_changing_the_regime_changes_the_weights() -> None:
    n = 100
    trend = {"TREND_UP": 1.0, "TREND_DOWN": 1.0, "RANGE": 0.1, "HIGH_VOL": 0.5}
    mean = {"TREND_UP": 0.1, "TREND_DOWN": 0.1, "RANGE": 1.0, "HIGH_VOL": 0.5}
    votes = [vote("trendy", 1.0, 1.0, n, trend), vote("meanrev", -1.0, 1.0, n, mean)]
    up, rng = (
        combine_at(votes, "TREND_UP", n - 1, group_cap=1.0),
        combine_at(votes, "RANGE", n - 1, group_cap=1.0),
    )
    assert up.weights["trendy"] > up.weights["meanrev"] and up.score > 0
    assert rng.weights["meanrev"] > rng.weights["trendy"] and rng.score < 0
    assert up.weights != rng.weights


def test_score_formula_confidence_and_agreement() -> None:
    n = 50
    votes = [
        vote("a", 1.0, 0.8, n),
        vote("b", 1.0, 0.4, n),
        vote("c", 0.0, 1.0, n),
        vote("d", -1.0, 0.5, n),
    ]
    c = combine_at(votes, "TREND_UP", n - 1)
    w = 0.25  # equal weights on cold start, identical affinity
    assert c.score == pytest.approx(w * (0.8 + 0.4 + 0 - 0.5))
    assert c.agreement == pytest.approx(0.5)  # a and b vote with the sign of the score
    assert c.confidence == pytest.approx(abs(c.score) * 0.5)
    assert c.action == ("BUY" if c.score >= 0.25 else "HOLD")
    assert sum(c.weights.values()) == pytest.approx(1.0)


def test_perf_weighting_softmax_and_floor_and_cold_start() -> None:
    n = 200
    good, bad = vote("good", 1.0, 1.0, n), vote("bad", -1.0, 1.0, n)
    good.perf, bad.perf = np.full(n, 2.0), np.full(n, -1.0)  # negative perf is floored at 0
    c = combine_at([good, bad], "TREND_UP", n - 1, group_cap=1.0)
    e = np.exp(np.array([2.0, 0.0]) / 0.5)
    assert c.weights["good"] == pytest.approx(e[0] / e.sum())
    cold = combine_at([vote("x", 1.0, 1.0, n), vote("y", -1.0, 1.0, n)], "TREND_UP", n - 1)
    assert cold.weights["x"] == pytest.approx(0.5)  # < 126 OOS bars: uniform
    equal = combine_at([good, bad], "TREND_UP", n - 1, method="equal_weight", group_cap=1.0)
    assert equal.weights["good"] == pytest.approx(0.5)
    ro = combine_at(
        [vote("p", 1.0, 1.0, n, AFF), vote("q", 1.0, 1.0, n, {**AFF, "TREND_UP": 0.5})],
        "TREND_UP",
        n - 1,
        method="regime_only",
        group_cap=1.0,
    )
    assert ro.weights["p"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        combine_at([good], "TREND_UP", n - 1, method="nope")


def test_redundant_group_is_capped() -> None:
    n = 200
    twins = [
        vote(f"twin{k}", 1.0, 1.0, n, noise=7) for k in range(5)
    ]  # identical state paths: one group
    others = [vote(f"other{k}", 1.0, 1.0, n, noise=20 + k) for k in range(3)]
    c = combine_at([*twins, *others], "TREND_UP", n - 1)
    assert len(c.groups) >= 1 and set(c.groups[0]) == {f"twin{k}" for k in range(5)}
    share = sum(c.weights[f"twin{k}"] for k in range(5))
    n_groups = 1 + 3
    assert share == pytest.approx(
        max(0.25, 1 / n_groups), abs=1e-9
    )  # the cap is max(25%, 1/groups)
    assert sum(c.weights.values()) == pytest.approx(1.0)


def test_gated_strategy_is_capped_and_cannot_move_the_ensemble_alone() -> None:
    n = 100
    gated = vote("sentiment", 1.0, 1.0, n, prior=5.0, gated=True)
    live = [vote(f"l{k}", -1.0, 1.0, n, noise=30 + k) for k in range(3)]
    c = combine_at([gated, *live], "TREND_UP", n - 1)
    assert c.weights["sentiment"] == pytest.approx(0.25)
    alone = combine_at([gated], "TREND_UP", n - 1)
    assert alone.confidence == 0.0  # excluded from agreement, so no confidence on its own


def test_rolling_sharpe_floor_and_cold_start() -> None:
    r = pd.Series(np.r_[np.full(10, np.nan), np.random.default_rng(0).normal(0.001, 0.01, 400)])
    s = rolling_sharpe(r, 126)
    assert s.iloc[:135].isna().all() and s.iloc[135:].notna().all() and (s.dropna() >= 0).all()
    down = rolling_sharpe(
        pd.Series(np.linspace(0.0, -0.01, 300) + 1e-3 * np.sin(np.arange(300))), 126
    )
    assert (down.dropna() == 0).all()


def test_votes_from_signals_maps_actions() -> None:
    sig = pd.DataFrame({"action": ["BUY", "HOLD", "SELL"], "confidence": [0.5, 0.0, 1.0]})
    v = votes_from_signals("k", sig, AFF)
    assert v.state.tolist() == [1.0, 0.0, -1.0]
    # a long/flat strategy's SELL is "out of the market": no bearish vote (D168)
    assert votes_from_signals("k", sig, AFF, long_flat=True).state.tolist() == [1.0, 0.0, 0.0]
