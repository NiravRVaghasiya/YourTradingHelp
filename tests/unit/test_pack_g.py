"""Pack G (intraday and session) indicators on intraday bars (spec 6.2.7, 11.1, 11.2)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.unit.test_resample_htf import make
from yourtradinghelp.core import clock
from yourtradinghelp.core.config import load_config
from yourtradinghelp.features.base import IndicatorContext
from yourtradinghelp.features.registry import get_indicator, list_indicators

CONFIG = Path(__file__).resolve().parents[2] / "config" / "yourtradinghelp.yaml"
SESSIONS = load_config(CONFIG).sessions
B = make("xnys", "5m", date(2022, 3, 7), date(2022, 3, 18), symbol="SPY")  # 10 sessions
FX = make("fx", "15m", date(2022, 3, 7), date(2022, 3, 18), symbol="EURUSD")
CTX = IndicatorContext(calendar="xnys", sessions=SESSIONS, spread=0.01)
FXCTX = IndicatorContext(calendar="fx", sessions=SESSIONS, spread=0.0001)
PACK = [c for c in list_indicators(pack="intraday")]
SMALL: dict[str, dict[str, int]] = {"adr": {"n": 5}, "htf_trend": {"n": 5}}  # 10 sessions of data
SET = settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def run(id_: str, bars: pd.DataFrame = B, ctx: IndicatorContext = CTX, **p: object) -> pd.DataFrame:
    return get_indicator(id_, **p).run(bars, ctx)


def day(d: date) -> pd.DataFrame:
    return B[B.index.tz_convert(clock.NY).date == d]


def test_pack_g_lists_the_built_indicators() -> None:
    assert {c.id for c in PACK} >= {
        "session_vwap", "opening_range", "initial_balance", "prev_levels", "pivots", "gap",
        "tod_rvol", "intraday_vol", "bvc", "overnight_split", "overnight_first30", "session_hl",
        "time_context", "spread_atr", "ema_ribbon",
    }  # fmt: skip
    assert all(c.causal and c.reference and c.pack == "intraday" for c in PACK)


@pytest.mark.parametrize("cls", PACK, ids=lambda c: c.id)
def test_outputs_are_declared_and_finite_or_nan(cls: type) -> None:
    bars, ctx = (FX, FXCTX) if cls.id == "session_hl" else (B, CTX)
    out = cls(**SMALL.get(cls.id, {})).run(bars, ctx)
    assert list(out.columns) == cls.outputs and out.index.equals(bars.index)
    assert not np.isinf(out.to_numpy()).any()
    assert out.notna().any().any(), "something must be defined on 10 sessions of data"


@pytest.mark.parametrize("cls", PACK, ids=lambda c: c.id)
@given(t=st.integers(min_value=1, max_value=len(B)))
@SET
def test_prefix_invariance(cls: type, t: int) -> None:
    bars, ctx = (FX, FXCTX) if cls.id == "session_hl" else (B, CTX)
    t = min(t, len(bars))
    full = cls(**SMALL.get(cls.id, {})).run(bars, ctx)
    part = cls(**SMALL.get(cls.id, {})).run(bars.iloc[:t], ctx)
    np.testing.assert_allclose(
        part.iloc[-1].to_numpy(), full.iloc[t - 1].to_numpy(), rtol=1e-9, atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize("cls", PACK, ids=lambda c: c.id)
@given(seed=st.integers(0, 1000), t=st.integers(min_value=60, max_value=len(B) - 2))
@SET
def test_shuffle_future(cls: type, seed: int, t: int) -> None:
    bars, ctx = (FX, FXCTX) if cls.id == "session_hl" else (B, CTX)
    t = min(t, len(bars) - 2)
    rng = np.random.default_rng(seed)
    d = bars.copy()
    cols = ["open", "high", "low", "close", "volume"]
    tail = d.iloc[t + 1 :][cols].to_numpy()
    d.iloc[t + 1 :, [d.columns.get_loc(c) for c in cols]] = tail[rng.permutation(len(tail))] * 1.5
    a = cls(**SMALL.get(cls.id, {})).run(d, ctx).iloc[: t + 1].to_numpy()
    b = cls(**SMALL.get(cls.id, {})).run(bars, ctx).iloc[: t + 1].to_numpy()
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True)


def test_session_vwap_resets_each_session_and_matches_a_hand_computation() -> None:
    d = day(date(2022, 3, 8))
    v = run("session_vwap")
    sub = v.loc[d.index]
    p = (d["high"] + d["low"] + d["close"]) / 3
    w = d["volume"]
    assert sub["vwap"].iloc[-1] == pytest.approx((p * w).sum() / w.sum(), rel=1e-9)
    assert sub["vwap"].iloc[0] == pytest.approx(
        p.iloc[0], rel=1e-6
    )  # the new session starts afresh
    sd = np.sqrt((p * p * w).sum() / w.sum() - ((p * w).sum() / w.sum()) ** 2)
    assert sub["upper2"].iloc[-1] - sub["vwap"].iloc[-1] == pytest.approx(2 * sd, rel=1e-6)
    assert sub["z"].iloc[-1] == pytest.approx(
        (d["close"].iloc[-1] - sub["vwap"].iloc[-1]) / sd, rel=1e-6
    )


def test_opening_range_is_nan_until_it_closes_then_constant_for_the_session() -> None:
    d = day(date(2022, 3, 8))
    o = run("opening_range", minutes=15).loc[d.index]
    assert o["high"].iloc[:2].isna().all() and o["high"].iloc[2:].notna().all()
    assert (
        o["high"].iloc[2] == d["high"].iloc[:3].max()
        and o["low"].iloc[2] == d["low"].iloc[:3].min()
    )
    assert (o["high"].iloc[2:] == o["high"].iloc[2]).all()
    above = o["dist"][d["close"] > o["high"]]
    assert (above > 0).all()
    assert (o["dist"].iloc[2:][(d["close"] <= o["high"]) & (d["close"] >= o["low"])] == 0).all()


def test_initial_balance_extension_is_in_units_of_its_range() -> None:
    d = day(date(2022, 3, 8))
    ib = run("initial_balance").loc[d.index]
    assert ib["high"].iloc[:11].isna().all() and ib["high"].iloc[11] == d["high"].iloc[:12].max()
    r = ib["range"].iloc[-1]
    c = d["close"].iloc[-1]
    want = (
        (c - ib["high"].iloc[-1]) / r
        if c > ib["high"].iloc[-1]
        else ((c - ib["low"].iloc[-1]) / r if c < ib["low"].iloc[-1] else 0.0)
    )
    assert ib["ext"].iloc[-1] == pytest.approx(want)


def test_previous_levels_pivots_and_gap_use_the_finished_previous_session() -> None:
    prev, cur = day(date(2022, 3, 8)), day(date(2022, 3, 9))
    lv = run("prev_levels").loc[cur.index]
    assert (lv["day_high"] == prev["high"].max()).all() and (
        lv["day_low"] == prev["low"].min()
    ).all()
    assert (lv["day_close"] == prev["close"].iloc[-1]).all()
    h, lo, c = prev["high"].max(), prev["low"].min(), prev["close"].iloc[-1]
    pp = (h + lo + c) / 3
    cl = run("pivots", kind="classic").loc[cur.index]
    assert cl["pp"].iloc[0] == pytest.approx(pp) and cl["r1"].iloc[0] == pytest.approx(2 * pp - lo)
    fib = run("pivots", kind="fibonacci").loc[cur.index]
    assert fib["r2"].iloc[0] == pytest.approx(pp + 0.618 * (h - lo))
    woo = run("pivots", kind="woodie").loc[cur.index]
    assert woo["pp"].iloc[0] == pytest.approx((h + lo + 2 * c) / 4)
    cam = run("pivots", kind="camarilla").loc[cur.index]
    assert cam["r1"].iloc[0] == pytest.approx(c + (h - lo) * 1.1 / 12)
    g = run("gap").loc[cur.index]
    assert g["gap_pct"].iloc[0] == pytest.approx((cur["open"].iloc[0] / c - 1) * 100)
    first_session = run("gap").loc[day(date(2022, 3, 7)).index]
    assert first_session["gap_pct"].isna().all()
    # previous week levels exist from the second week on
    wk = run("prev_levels").loc[day(date(2022, 3, 14)).index]
    first_week = B[B.index.tz_convert(clock.NY).date < date(2022, 3, 12)]
    assert (wk["week_high"] == first_week["high"].max()).all()


def test_relative_volume_is_one_for_a_flat_volume_profile_and_buy_sell_sum_to_volume() -> None:
    flat = B.copy()
    flat["volume"] = 1000.0
    r = run("tod_rvol", flat)["rvol"]
    assert r.iloc[: 5 * 78].isna().all() and (r.dropna() == 1.0).all()
    bv = run("bvc")
    assert (bv["buy"] + bv["sell"]).dropna().to_numpy() == pytest.approx(
        B["volume"].loc[bv.dropna().index].to_numpy()
    )


def test_realised_variance_bipower_and_overnight_split() -> None:
    d = day(date(2022, 3, 8))
    iv = run("intraday_vol").loc[d.index]
    r = np.log(d["close"]).diff().dropna()
    assert iv["rv"].iloc[-1] == pytest.approx((r**2).sum())
    assert iv["bv"].iloc[-1] == pytest.approx(np.pi / 2 * (r.abs() * r.abs().shift(1)).sum())
    ov = run("overnight_split").loc[d.index]
    assert ov["intraday"].iloc[-1] == pytest.approx(d["close"].iloc[-1] / d["open"].iloc[0] - 1)
    f = run("overnight_first30").loc[d.index]
    assert f["first30"].iloc[:5].isna().all() and f["first30"].iloc[5] == pytest.approx(
        d["close"].iloc[5] / d["open"].iloc[0] - 1
    )
    assert f["signal"].iloc[5] == pytest.approx(f["overnight"].iloc[5] + f["first30"].iloc[5])


def test_time_context_and_session_ranges_follow_dst_correct_windows() -> None:
    d = day(date(2022, 3, 8))
    tc = run("time_context").loc[d.index]
    assert tc["min_since_open"].iloc[0] == 5 and tc["min_to_close"].iloc[-1] == 0
    assert tc["dow"].iloc[0] == 1
    hl = run("session_hl", FX, FXCTX)
    # London 08:00-17:00 London time on 9 Mar (GMT) and 16 Mar (GMT; the US changed clocks on 13 Mar)
    for dd in (date(2022, 3, 9), date(2022, 3, 16)):
        o, c = clock.session_window_utc(SESSIONS["london"], dd)
        m = FX[(FX.index >= o) & (FX["close_ts"] <= c)]
        row = hl.loc[FX.index[FX["close_ts"] == c][0]]
        assert row["london_high"] == pytest.approx(m["high"].max())
        assert row["london_low"] == pytest.approx(m["low"].min())
    # New York 08:00-17:00 New York time shifts by one hour in UTC across 13 March
    o1, _ = clock.session_window_utc(SESSIONS["newyork_fx"], date(2022, 3, 11))
    o2, _ = clock.session_window_utc(SESSIONS["newyork_fx"], date(2022, 3, 14))
    assert (o1.hour, o2.hour) == (13, 12)
    # the Asian range stops when London opens, and is flagged done from then on
    lon, _ = clock.session_window_utc(SESSIONS["london"], date(2022, 3, 9))
    row = hl.loc[FX.index[FX["close_ts"] == lon][0]]
    assert row["asia_done"] == 1.0
    asia = FX[
        (FX.index >= clock.session_window_utc(SESSIONS["tokyo"], date(2022, 3, 9))[0])
        & (FX["close_ts"] <= lon)
    ]
    assert row["asia_high"] == pytest.approx(asia["high"].max())


def test_spread_atr_and_ema_ribbon() -> None:
    s = run("spread_atr")
    assert s["ratio"].iloc[14] == pytest.approx(0.01 / _atr(B)[14])
    rb = run("ema_ribbon")
    assert set(rb["order"].dropna().unique()) <= {-1.0, 0.0, 1.0}
    assert rb["order"].iloc[:54].isna().all()


def _atr(df: pd.DataFrame) -> np.ndarray:
    from yourtradinghelp.features import _math

    return _math.atr_wilder(df, 14)
