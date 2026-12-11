"""Packs H (swing) and I (position) on daily bars (spec 6.2.7, 11.1, 11.2)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.helpers import make_bars
from yourtradinghelp.core import clock
from yourtradinghelp.features.base import IndicatorContext
from yourtradinghelp.features.registry import get_indicator, list_indicators

BARS = make_bars(start=date(2015, 1, 2), end=date(2022, 12, 30)).set_index("ts", drop=False)
CTX = IndicatorContext(calendar="xnys")
PACKS = [c for p in ("swing", "position") for c in list_indicators(pack=p)]
SET = settings(max_examples=6, deadline=None, suppress_health_check=[HealthCheck.too_slow])
FULL = {c.id: c().run(BARS, CTX) for c in PACKS}


def tiny(
    close: list[float],
    high: list[float] | None = None,
    low: list[float] | None = None,
    vol: list[float] | None = None,
) -> pd.DataFrame:
    n = len(close)
    idx = pd.date_range("2022-01-03", periods=n, freq="B", tz="UTC")
    c = np.array(close, float)
    return pd.DataFrame(
        {"open": c, "high": np.array(high if high else c + 1, float), "low": np.array(low if low else c - 1, float),
         "close": c, "volume": np.array(vol if vol else [100.0] * n)}, index=idx,
    )  # fmt: skip


def test_both_packs_are_built() -> None:
    ids = {c.id for c in PACKS}
    assert {
        "nr_inside",
        "heikin_ashi",
        "swing_structure",
        "fib_retrace",
        "elder_impulse",
        "td_setup",
        "mtf_agreement",
        "pocket_pivot",
    } <= ids
    assert {
        "htf_sma",
        "weinstein_stage",
        "coppock",
        "htf_momentum",
        "drawdown_ath",
        "seasonality",
        "vol_target_weight",
        "mayer_multiple",
        "shiller_cape",
    } <= ids
    assert all(c.causal and c.reference for c in PACKS)


@pytest.mark.parametrize("cls", PACKS, ids=lambda c: c.id)
def test_declared_outputs_and_no_infinities(cls: type) -> None:
    out = FULL[cls.id]
    assert list(out.columns) == cls.outputs and out.index.equals(BARS.index)
    assert not np.isinf(out.to_numpy()).any()
    if cls.id not in ("shiller_cape", "mayer_multiple"):
        assert out.notna().any().any()


@pytest.mark.parametrize("cls", PACKS, ids=lambda c: c.id)
@given(t=st.integers(min_value=1, max_value=len(BARS)))
@SET
def test_prefix_invariance(cls: type, t: int) -> None:
    part = cls().run(BARS.iloc[:t], CTX)
    np.testing.assert_allclose(
        part.iloc[-1].to_numpy(),
        FULL[cls.id].iloc[t - 1].to_numpy(),
        rtol=1e-9,
        atol=1e-12,
        equal_nan=True,
    )


@pytest.mark.parametrize("cls", PACKS, ids=lambda c: c.id)
@given(seed=st.integers(0, 1000), t=st.integers(min_value=300, max_value=len(BARS) - 2))
@SET
def test_shuffle_future(cls: type, seed: int, t: int) -> None:
    rng = np.random.default_rng(seed)
    d = BARS.copy()
    cols = ["open", "high", "low", "close", "volume"]
    tail = d.iloc[t + 1 :][cols].to_numpy()
    d.iloc[t + 1 :, [d.columns.get_loc(c) for c in cols]] = tail[rng.permutation(len(tail))] * 1.3
    a = cls().run(d, CTX).iloc[: t + 1].to_numpy()
    np.testing.assert_allclose(
        a, FULL[cls.id].iloc[: t + 1].to_numpy(), rtol=1e-9, atol=1e-12, equal_nan=True
    )


def test_nr_and_inside_bars() -> None:
    hi = [10, 12, 11, 13, 12.5, 12.6, 12.4, 12.45, 12.42]
    lo = [8, 9, 8.5, 9, 10, 10.1, 10.2, 12.40, 12.41]
    out = get_indicator("nr_inside").run(tiny([9] * 9, hi, lo))
    assert out["nr7"].iloc[-1] == 1.0 and out["nr4"].iloc[-1] == 1.0
    assert out["inside"].iloc[-1] == 1.0 and out["inside"].iloc[7] == 0.0


def test_td_setup_counts_to_nine_and_restarts() -> None:
    c = [10, 10, 10, 10] + [9.9 - 0.1 * i for i in range(12)]
    out = get_indicator("td_setup").run(tiny(c))["buy_setup"].to_numpy()
    assert list(out[4:13]) == [1, 2, 3, 4, 5, 6, 7, 8, 9] and out[13] == 1.0


def test_swing_pivot_is_confirmed_n_bars_late_and_never_moves() -> None:
    h = [1, 2, 3, 9, 3, 2, 1, 2, 3, 4, 3, 2]
    c = [x - 0.5 for x in h]
    ind = get_indicator("swing_structure", n=3)
    out = ind.run(tiny(c, h, [x - 1 for x in h]))
    assert np.isnan(out["swing_high"].iloc[5]) or out["swing_high"].iloc[5] != 9.0
    assert out["swing_high"].iloc[6] == 9.0  # the pivot at index 3 is confirmed at index 6
    assert (out["swing_high"].iloc[6:] == 9.0).all()


def test_heikin_ashi_streak_and_elder_impulse_range() -> None:
    up = tiny(list(np.linspace(10, 30, 60)))
    ha = get_indicator("heikin_ashi").run(up)
    assert ha["trend"].iloc[-1] == 1.0 and ha["streak"].iloc[-1] >= 30
    imp = get_indicator("elder_impulse").run(up)["impulse"].dropna()
    assert imp.iloc[-1] == 1.0 and set(imp.unique()) <= {-1.0, 0.0, 1.0}


def test_htf_sma_uses_completed_months_only() -> None:
    sma = FULL["htf_sma"]  # default: 10-month SMA
    ind = get_indicator("htf_sma", tf="1M", n=3)
    out = ind.run(BARS, CTX)
    month_close = BARS["close"].groupby(BARS.index.tz_convert(clock.NY).to_period("M")).last()
    d = pd.Timestamp("2022-06-14", tz="UTC") + pd.Timedelta(hours=14)
    row = out.loc[BARS.index[BARS.index.get_indexer([d], method="nearest")[0]]]
    assert row["sma"] == pytest.approx(
        month_close.loc[pd.Period("2022-03") : pd.Period("2022-05")].mean()
    )
    last_day = BARS.index[BARS.index.tz_convert(clock.NY).date == date(2022, 6, 30)][0]
    assert out.loc[last_day, "sma"] == pytest.approx(
        month_close.loc[pd.Period("2022-04") : pd.Period("2022-06")].mean()
    )
    assert sma["above"].dropna().isin([0.0, 1.0]).all()


def test_weinstein_stage_and_weekly_monthly_momentum_ranges() -> None:
    st_ = FULL["weinstein_stage"]["stage"].dropna()
    assert set(st_.unique()) <= {1.0, 2.0, 3.0, 4.0} and len(st_) > 1000
    hm = FULL["htf_momentum"]
    assert hm["w_rsi"].dropna().between(0, 100).all() and hm["m_rsi"].dropna().between(0, 100).all()


def test_drawdown_and_vol_target() -> None:
    dd = FULL["drawdown_ath"]
    assert (
        (dd["drawdown"] <= 0).all()
        and dd["drawdown"].iloc[0] == 0
        and dd["bars_since_ath"].iloc[0] == 0
    )
    w = FULL["vol_target_weight"]["weight"].dropna()
    assert (w > 0).all() and (w <= 1.0).all()


def test_turn_of_month_uses_the_exchange_calendar() -> None:
    tom = FULL["seasonality"]["turn_of_month"]
    ny = BARS.index.tz_convert(clock.NY).date
    pick = lambda d: tom[ny == d].iloc[0]  # noqa: E731
    assert pick(date(2022, 3, 31)) == 1.0  # last trading day of March
    assert [pick(date(2022, 4, d)) for d in (1, 4, 5, 6)] == [1.0, 1.0, 1.0, 0.0]
    avg = FULL["seasonality"]["moy_avg"]
    assert avg[BARS.index < pd.Timestamp("2016-01-01", tz="UTC")].isna().all()  # needs a prior year


def test_shiller_cape_is_visible_only_from_its_available_from() -> None:
    s = pd.DataFrame(
        {
            "available_from": [datetime(2022, 3, 1, tzinfo=UTC), datetime(2022, 4, 1, tzinfo=UTC)],
            "value": [30.0, 32.0],
        }
    )
    out = get_indicator("shiller_cape").run(
        BARS, IndicatorContext(calendar="xnys", context={"CAPE": s})
    )
    ny = BARS.index.tz_convert(clock.NY).date
    assert np.isnan(out["cape"][ny == date(2022, 2, 28)].iloc[0])
    assert out["cape"][ny == date(2022, 3, 10)].iloc[0] == 30.0
    assert out["cape"][ny == date(2022, 4, 8)].iloc[0] == 32.0


def test_mtf_agreement_is_a_mean_of_signs() -> None:
    sc = get_indicator("mtf_agreement", base="1d").run(BARS, CTX)["score"].dropna()
    assert sc.between(-1, 1).all() and set(np.round(sc.unique(), 6)) <= {-1.0, 0.0, 1.0}
