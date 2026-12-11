"""Hand-checked behaviour of strategies 4-11 (spec 6.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.helpers import make_trend_bars
from yourtradinghelp.strategies.base import StrategyError, run_strategy
from yourtradinghelp.strategies.registry import get_strategy

TREND = make_trend_bars(end=pd.Timestamp("2018-12-31").date()).set_index("ts", drop=False)


def frame(close: list[float], hl: float = 0.5, vol: float = 1000.0) -> pd.DataFrame:
    c = np.array(close, dtype=float)
    idx = pd.date_range("2022-01-03", periods=len(c), freq="B", tz="UTC")
    return pd.DataFrame(
        {"open": c, "high": c + hl, "low": c - hl, "close": c, "volume": vol}, index=idx
    )


def test_keys_roundtrip_for_week2_strategies() -> None:
    for key in (
        "supertrend@10_3", "rsi_extreme@14_30_70", "bollinger_bounce@20_2", "zscore_revert@20",
        "roc@20", "tsmom_12_1", "atr_breakout@14_2", "keltner_squeeze@20",
    ):  # fmt: skip
        assert get_strategy(key).key == key
    with pytest.raises(StrategyError):
        get_strategy("rsi_extreme@14_70_30")  # lo must be below hi


def test_supertrend_follows_direction_and_confidence_formula() -> None:
    out = run_strategy(get_strategy("supertrend@10_3"), TREND)
    s = get_strategy("supertrend@10_3")
    frame_ = TREND.copy()
    fs = pd.concat(
        [
            TREND,
            __import__("yourtradinghelp.features.pipeline", fromlist=["x"])
            .FeatureStore(TREND)
            .frame(s.required_features())
            .drop(columns=TREND.columns),
        ],
        axis=1,
    )
    d = fs["st.direction"]
    ok = out.index[s.warmup() :]
    assert ((out.loc[ok, "action"] == "BUY") == (d.loc[ok] > 0)).all()
    row = out.loc[ok[100]]
    adx = fs.loc[ok[100], "adx.adx"]
    assert row["confidence"] == pytest.approx(min(1.0, 0.6 + 0.4 * adx / 50))
    assert frame_.shape[0] == len(out)


def test_rsi_extreme_buys_oversold_pullback_in_uptrend_only() -> None:
    up = [100 + 0.5 * i for i in range(260)]
    pull = [up[-1] - 3 * k for k in range(1, 9)]  # sharp pullback, still above SMA200
    s = get_strategy("rsi_extreme@14_30_70")
    out = run_strategy(s, frame(up + pull + [pull[-1] + 1]))
    assert out["action"].iloc[-3] == "BUY" or out["action"].iloc[-2] == "BUY"
    assert out["evidence"].iloc[-2]["rsi"] < 30 or out["evidence"].iloc[-1]["rsi"] < 40
    # the same pullback in a long downtrend (close below SMA200) never buys
    down = [300 - 0.5 * i for i in range(260)]
    out2 = run_strategy(s, frame(down + [down[-1] - 3 * k for k in range(1, 9)]))
    assert (out2["action"].iloc[s.warmup() :] == "SELL").all()


def test_bollinger_bounce_event_and_expiry() -> None:
    base = [100.0, 100.5] * 40
    dip = base + [92.0, 100.2] + [100.0, 100.4] * 30
    s = get_strategy("bollinger_bounce@20_2")
    out = run_strategy(s, frame(dip))
    i = len(base) + 1  # first bar back inside the band
    assert out["action"].iloc[i] == "BUY" or out["action"].iloc[i + 1] == "BUY"
    assert out["action"].iloc[-1] == "SELL"  # expired long before the end (state forgets its event)


def test_zscore_revert_enters_below_minus_two_and_exits_near_zero() -> None:
    close = (
        [100.0 + (0.3 if i % 2 else -0.3) for i in range(100)]
        + [90.0]
        + [92.0, 95.0, 98.0, 99.8, 100.0, 100.0, 100.0]
    )
    s = get_strategy("zscore_revert@20")
    out = run_strategy(s, frame(close))
    e = pd.DataFrame(list(out["evidence"]), index=out.index)
    z = e["z"]
    k = out.index[100]
    assert out.loc[k, "action"] == "BUY" and z.loc[k] < -2
    exited = out.index[(np.arange(len(out)) > 100) & (z.abs() < 0.5).to_numpy()]
    assert out.loc[exited[0], "action"] == "SELL"


def test_roc_confidence_is_percentile() -> None:
    out = run_strategy(get_strategy("roc@20"), TREND)
    w = get_strategy("roc@20").warmup()
    assert out["confidence"].iloc[w:].between(0, 1).all()
    assert out["confidence"].iloc[w:].nunique() > 50


def test_tsmom_changes_state_only_on_first_bar_of_a_month() -> None:
    out = run_strategy(get_strategy("tsmom_12_1"), TREND)
    w = get_strategy("tsmom_12_1").warmup()
    a = out["action"].iloc[w:]
    changes = a.index[(a != a.shift(1)).to_numpy()][1:]
    months = pd.DatetimeIndex(TREND.index).month
    first_of_month = {
        t for t, m, pm in zip(TREND.index, months, [0, *months[:-1]], strict=True) if m != pm
    }
    assert len(changes) >= 2 and set(changes) <= first_of_month
    row = out.iloc[-1]
    assert abs(row["evidence"]["mom_pct"]) > 0


def test_atr_breakout_triggers_on_gap_up_and_expires() -> None:
    close = (
        [100.0 + (0.4 if i % 2 else 0.0) for i in range(80)]
        + [110.0]
        + [110.0 + (0.4 if i % 2 else 0.0) for i in range(80)]
    )
    s = get_strategy("atr_breakout@14_2")
    out = run_strategy(s, frame(close))
    assert (
        out["action"].iloc[80] == "BUY"
        and out["evidence"].iloc[80]["move"] == pytest.approx(10.0 - 0.0, abs=0.5)
        or out["action"].iloc[81] == "BUY"
    )
    assert out["action"].iloc[-1] == "SELL"  # more than MAX_AGE bars later


def test_keltner_squeeze_needs_a_release_after_five_squeeze_bars() -> None:
    quiet = [100.0 + 0.05 * ((-1) ** i) for i in range(130)]
    burst = [100.0 + 2.0 * k for k in range(1, 8)]
    s = get_strategy("keltner_squeeze@20")
    out = run_strategy(s, frame(quiet + burst + [burst[-1]] * 3, hl=0.1))
    sig = out.iloc[len(quiet) : len(quiet) + 10]
    assert (sig["action"] == "BUY").any()
    assert out["evidence"].iloc[-1]["length"] >= 5
