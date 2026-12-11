"""lgbm_direction (strategy 12): label, leakage, causality, artifacts, ablation (spec 6.3.1, 11.2)."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from tests.helpers import LATE, make_trend_bars
from yourtradinghelp.backtest.costs import EquityCosts
from yourtradinghelp.backtest.engine import BacktestParams
from yourtradinghelp.backtest.walkforward import run_walkforward
from yourtradinghelp.core.config import Finality
from yourtradinghelp.data.ingest import normalize_bars
from yourtradinghelp.data.synthetic import SyntheticAdapter
from yourtradinghelp.features.pipeline import FeatureStore
from yourtradinghelp.strategies.base import check_output
from yourtradinghelp.strategies.ml.lgbm_direction import (
    HYPERPARAMS,
    LgbmDirection,
    auc_score,
    oos_auc,
    run_ablation,
)
from yourtradinghelp.strategies.registry import get_strategy

COSTS, PARAMS = EquityCosts(10, 5), BacktestParams()


def ar1_bars(n_end: date = date(2019, 12, 31), phi: float = 0.45, seed: int = 5) -> pd.DataFrame:
    """Bars whose daily returns are AR(1): the previous return predicts the next one."""
    raw = SyntheticAdapter(seed=seed).fetch("SPY", date(2012, 1, 3), n_end)
    n = len(raw)
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = phi * r[i - 1] + rng.normal(0, 0.01)
    close = 100 * np.exp(np.cumsum(r))
    prev = np.concatenate([[100.0], close[:-1]])
    raw = raw.assign(
        open=prev,
        high=np.maximum(prev, close) * 1.002,
        low=np.minimum(prev, close) * 0.998,
        close=close,
        adj_close=close,
    )
    bars, _ = normalize_bars(
        raw,
        symbol="SPY",
        timeframe="1d",
        source="synthetic",
        calendar="xnys",
        fetched_at=LATE,
        finality=Finality(),
    )
    return bars.set_index("ts", drop=False)


@pytest.fixture(scope="module")
def trend() -> pd.DataFrame:
    return make_trend_bars(end=date(2021, 12, 31)).set_index("ts", drop=False)


def test_key_registry_and_hyperparameters() -> None:
    s = get_strategy("lgbm_direction@h1")
    assert s.key == "lgbm_direction@h1" and s.is_trainable() and s.purge == 2  # h + 1
    assert (
        HYPERPARAMS["num_leaves"] == 15
        and HYPERPARAMS["learning_rate"] == 0.03
        and HYPERPARAMS["min_data_in_leaf"] == 50
    )
    assert get_strategy("lgbm_direction@h3").purge == 4
    with pytest.raises(ValueError):
        LgbmDirection(feature_set="all")
    with pytest.raises(ValueError):
        LgbmDirection(drop="astrology")


def test_label_is_open_to_open_from_the_next_open() -> None:
    s = LgbmDirection()
    o = [100.0, 100.0, 100.0, 110.0, 110.0, 110.0]
    idx = pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC")
    df = pd.DataFrame({"open": o, "close": o}, index=idx)
    y = s.labels(df)
    # t=0: open[2]/open[1]-1 = 0 -> 0; t=1: open[3]/open[2]-1 = 10% -> 1; t=2: 0 -> 0; last two unknown
    assert y.iloc[:4].tolist() == [0.0, 1.0, 0.0, 0.0] and y.iloc[4:].isna().all()


def test_untrained_model_holds_and_features_are_normalised(trend: pd.DataFrame) -> None:
    s = LgbmDirection()
    frame = FeatureStore(trend).frame(s.required_features())
    out = s.generate(frame)
    check_output(s, frame, out)
    assert (out["action"] == "HOLD").all() and (out["reason"].iloc[500] == "model not trained")
    x = s.build_features(frame).dropna()
    assert (
        x.shape[1] == 21 and (x["sma20_dist"].abs() < 1).all() and x["rsi14"].between(0, 100).all()
    )
    assert len(LgbmDirection(feature_set="core+pro").feature_names) == 26


def test_fitted_model_is_prefix_invariant_and_reasons_are_grounded(trend: pd.DataFrame) -> None:
    s = LgbmDirection()
    frame = FeatureStore(trend).frame(s.required_features())
    s.fit(frame.iloc[:800])
    full = s.generate(frame)
    check_output(s, frame, full)
    assert (
        set(full["action"].iloc[800:]) <= {"BUY", "SELL", "HOLD"}
        and (full["action"].iloc[800:] != "HOLD").any()
    )
    for t in (900, 1200, 1500, len(frame)):
        part = s.generate(frame.iloc[:t]).iloc[-1]
        row = full.iloc[t - 1]
        assert part["action"] == row["action"] and part["reason"] == row["reason"]
        assert part["confidence"] == pytest.approx(row["confidence"], rel=1e-9)
    live = full.iloc[1000]
    assert live["reason"].startswith("P(up)=") and "drivers:" in live["reason"]
    ev = live["evidence"]
    assert f"{ev['p_up']:.2f}" in live["reason"]
    drivers = [k for k in ev if k not in ("p_up",) and not k.endswith("_contrib")]
    assert len(drivers) == 3 and all(
        f"{ev[d + '_contrib']:+.2f}" in live["reason"] for d in drivers
    )
    assert live["confidence"] == pytest.approx(abs(ev["p_up"] - 0.5) * 2)


def test_walk_forward_signals_ignore_the_future(trend: pd.DataFrame) -> None:
    """Changing every bar from T on must not change any signal before T (retraining included)."""
    t = 1700
    changed = trend.copy()
    cols = [changed.columns.get_loc(c) for c in ("open", "high", "low", "close")]
    changed.iloc[t:, cols] *= np.random.default_rng(1).uniform(0.6, 1.5, (len(trend) - t, 1))
    a = run_walkforward(
        trend, LgbmDirection(), COSTS, PARAMS, symbol="X", min_train=504, test_block=21
    ).signals
    b = run_walkforward(
        changed, LgbmDirection(), COSTS, PARAMS, symbol="X", min_train=504, test_block=21
    ).signals
    pd.testing.assert_frame_equal(
        a.iloc[:t].drop(columns="evidence"), b.iloc[:t].drop(columns="evidence")
    )
    pa = [e.get("p_up", -1) for e in a["evidence"].iloc[:t]]
    pb = [e.get("p_up", -1) for e in b["evidence"].iloc[:t]]
    np.testing.assert_allclose(pa, pb, rtol=1e-9)


def test_training_uses_only_the_training_window_plus_purge(trend: pd.DataFrame) -> None:
    s = LgbmDirection()
    wf = run_walkforward(trend, s, COSTS, PARAMS, symbol="X", min_train=504, test_block=21)
    assert len(s.fits) == len(wf.blocks)
    for fit_end, b in zip(s.fits, wf.blocks, strict=True):
        assert (
            fit_end == str(trend.index[b.train_end - 1].date()) and b.train_end == b.test_start - 2
        )
    assert (wf.signals["action"].iloc[: wf.blocks[0].test_start] == "HOLD").all()


def test_label_permutation_gives_chance_level_auc_and_real_labels_learn() -> None:
    bars = ar1_bars()
    real = LgbmDirection()
    wf = run_walkforward(bars, real, COSTS, PARAMS, symbol="X", min_train=504, test_block=21)
    first = wf.blocks[0].test_start
    auc_real = oos_auc(real, bars, wf.signals, first)
    assert auc_real > 0.58, auc_real  # the AR(1) structure is learnable
    perm = LgbmDirection()
    perm.shuffle_labels = 11
    wfp = run_walkforward(bars, perm, COSTS, PARAMS, symbol="X", min_train=504, test_block=21)
    auc_perm = oos_auc(perm, bars, wfp.signals, first)
    assert abs(auc_perm - 0.5) <= 0.03, auc_perm  # spec 11.2 ML leakage: 0.5 +/- 0.03


def test_auc_helper() -> None:
    assert auc_score(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc_score(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert auc_score(np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3])) == 0.5
    assert auc_score(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_artifacts_saved_with_metadata(trend: pd.DataFrame, tmp_path) -> None:  # type: ignore[no-untyped-def]
    s = LgbmDirection()
    s.artifact_dir = tmp_path / "lgbm" / "SPY"
    frame = FeatureStore(trend).frame(s.required_features())
    s.fit(frame.iloc[:700])
    end = str(trend.index[699].date())
    assert (s.artifact_dir / f"{end}.txt").stat().st_size > 1000
    meta = json.loads((s.artifact_dir / f"{end}.json").read_text(encoding="utf-8"))
    assert meta["train_end"] == end and len(meta["features"]) == 21 and meta["rounds"] == 300


def test_feature_ablation_reports_each_category() -> None:
    bars = make_trend_bars(start=date(2015, 1, 2), end=date(2018, 12, 31)).set_index(
        "ts", drop=False
    )
    t = run_ablation(bars, COSTS, PARAMS, min_train=504, test_block=63)
    assert t["dropped"].iloc[0] == "none" and set(t["dropped"]) == {
        "none",
        "momentum",
        "trend",
        "volatility",
        "volume",
        "statistical",
    }
    assert t["d_auc"].iloc[0] == 0.0 and t["auc"].between(0.3, 0.7).all()


def test_core_plus_pro_runs_end_to_end(trend: pd.DataFrame) -> None:
    s = LgbmDirection(feature_set="core+pro")
    wf = run_walkforward(trend, s, COSTS, PARAMS, symbol="X", min_train=504, test_block=63)
    assert s.model is not None and "oos" not in wf.slices
    assert wf.slices["full"].output.metrics["n_trades"] >= 0
    assert s.key == "lgbm_direction@h1_core+pro_"
