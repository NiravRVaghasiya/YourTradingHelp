from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from yourtradinghelp.data.synthetic import SyntheticAdapter


def test_deterministic_and_seeded() -> None:
    a = SyntheticAdapter(seed=1).fetch("SPY", date(2021, 1, 4), date(2021, 12, 31))
    b = SyntheticAdapter(seed=1).fetch("SPY", date(2021, 1, 4), date(2021, 12, 31))
    c = SyntheticAdapter(seed=2).fetch("SPY", date(2021, 1, 4), date(2021, 12, 31))
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["close"], c["close"])
    assert not np.allclose(
        a["close"],
        SyntheticAdapter(seed=1).fetch("QQQ", date(2021, 1, 4), date(2021, 12, 31))["close"],
    )


def test_daily_bars_do_not_change_when_range_changes() -> None:
    long_ = SyntheticAdapter().fetch("SPY", date(2020, 1, 2), date(2022, 12, 30))
    short = SyntheticAdapter().fetch("SPY", date(2021, 6, 1), date(2021, 9, 30))
    merged = long_.merge(short, on="ts", suffixes=("_l", "_s"))
    assert len(merged) == len(short) > 50
    np.testing.assert_array_equal(merged["close_l"], merged["close_s"])


def test_ohlc_consistent_and_positive() -> None:
    df = SyntheticAdapter().fetch("BTC-USD", date(2021, 1, 1), date(2021, 12, 31))
    assert len(df) == 365  # crypto is 24/7
    assert (df[["open", "high", "low", "close"]] > 0).all().all()
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    assert df["ts"].is_monotonic_increasing and df["ts"].is_unique


def test_equity_calendar_skips_holidays() -> None:
    df = SyntheticAdapter().fetch("SPY", date(2024, 12, 23), date(2024, 12, 27))
    assert pd.Timestamp("2024-12-25") not in set(df["ts"])
    assert len(df) == 4


def test_has_regime_variety() -> None:
    df = SyntheticAdapter().fetch("SPY", date(2010, 1, 4), date(2022, 12, 30))
    r = np.log(df["close"]).diff().dropna()
    roll = r.rolling(63).std().dropna()
    assert roll.max() > 1.8 * roll.min()  # calm and stressed stretches exist
