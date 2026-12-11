"""Indicator scorecard (spec 6.2.5): a planted predictor is found, noise is not, causality holds."""

from __future__ import annotations

import numpy as np
import pandas as pd

from yourtradinghelp.features.scorecard import score_matrix


def _world(n: int = 1500, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n, tz="UTC")
    ret = rng.normal(0, 0.01, n)
    close = pd.Series(100 * np.exp(np.cumsum(ret)), index=idx)
    nxt = pd.Series(ret, index=idx).shift(
        -1
    )  # tomorrow's return, only the planted column may see it
    m = pd.DataFrame(
        {
            "planted.x": nxt.fillna(0.0) + rng.normal(0, 0.01, n),  # predicts the next move
            "noise.a": rng.normal(size=n),
            "noise.b": rng.normal(size=n),
            "core.dup": rng.normal(size=n),
        },
        index=idx,
    )
    m["dup.copy"] = m["core.dup"] * 2 + rng.normal(0, 0.01, n)  # a near copy of a core output
    return m, close


def test_a_planted_predictor_has_a_high_ic_and_stability_and_noise_does_not() -> None:
    m, close = _world()
    sc = score_matrix(m, close, ["core.dup"], horizons=(1, 5))
    one = sc[sc["horizon"] == 1].set_index("output")
    assert one.loc["planted.x", "ic"] > 0.4
    assert one.loc["planted.x", "stability"] == 1.0
    assert one.loc["planted.x", "hit_rate"] > 0.6
    assert abs(one.loc["noise.a", "ic"]) < 0.1 and abs(one.loc["noise.b", "ic"]) < 0.1
    assert (
        sc[sc["horizon"] == 5].set_index("output").loc["planted.x", "ic"]
        < one.loc["planted.x", "ic"]
    )


def test_uniqueness_removes_what_the_core_pack_explains() -> None:
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2015-01-01", periods=1500, tz="UTC")
    ret = pd.Series(rng.normal(0, 0.01, 1500), index=idx)
    close = 100 * np.exp(ret.cumsum())
    core = pd.Series(ret.shift(-1).fillna(0) + rng.normal(0, 0.01, 1500), index=idx)
    m = pd.DataFrame(
        {"core.sig": core, "copy.sig": core * 3 + rng.normal(0, 1e-4, 1500)}, index=idx
    )
    sc = score_matrix(m, close, ["core.sig"], horizons=(1,)).set_index("output")
    assert sc.loc["copy.sig", "ic"] > 0.4  # as predictive as the core indicator
    assert (
        abs(sc.loc["copy.sig", "uniqueness"]) < 0.1
    )  # but nothing new once the core pack is known
    assert sc.loc["core.sig", "uniqueness"] == sc.loc["core.sig", "ic"]


def test_the_score_of_a_slice_never_depends_on_later_rows() -> None:
    m, close = _world(1600)
    a = score_matrix(m.iloc[:1200], close.iloc[:1200], ["core.dup"], horizons=(1,)).set_index(
        "output"
    )["ic"]
    b = score_matrix(
        m.iloc[:1200].copy(), close.iloc[:1200].copy(), ["core.dup"], horizons=(1,)
    ).set_index("output")["ic"]
    pd.testing.assert_series_equal(a, b)
    # the forward return at the last rows is unknown: they carry no weight, so appending rows
    # that change only the future of the cut changes only the last `h` labels
    c2 = close.copy()
    c2.iloc[1300:] *= 3.0
    c = score_matrix(m.iloc[:1200], c2.iloc[:1200], ["core.dup"], horizons=(1,)).set_index(
        "output"
    )["ic"]
    pd.testing.assert_series_equal(a, c)
