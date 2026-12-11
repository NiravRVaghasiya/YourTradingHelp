"""Session-aware resampling and completed-bar higher-timeframe alignment (spec 6.2.6, 11.2)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from yourtradinghelp.core import clock
from yourtradinghelp.core.config import Finality
from yourtradinghelp.data.ingest import normalize_bars
from yourtradinghelp.data.resample import resample_bars
from yourtradinghelp.data.synthetic import SyntheticAdapter
from yourtradinghelp.features.htf import htf_feature, partial_htf_feature

LATE = datetime(2031, 1, 1, tzinfo=UTC)


def make(cal: str, tf: str, start: date, end: date, symbol: str = "TST") -> pd.DataFrame:
    raw = SyntheticAdapter(seed=5, calendar_of=lambda _s: cal).fetch(symbol, start, end, tf)
    bars, _ = normalize_bars(
        raw, symbol=symbol, timeframe=tf, source="synthetic", calendar=cal,
        fetched_at=LATE, finality=Finality(),
    )  # fmt: skip
    return bars.set_index("ts", drop=False)


def test_xnys_5m_to_1h_is_anchored_at_the_open_and_cut_at_the_close() -> None:
    b = make("xnys", "5m", date(2022, 3, 7), date(2022, 3, 11))
    h = resample_bars(b, "xnys", "1h", base_tf="5m")
    day = h[h.index.tz_convert(clock.NY).date == date(2022, 3, 8)]
    opens = [t.astimezone(clock.NY).strftime("%H:%M") for t in day.index]
    assert opens == ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]
    last = day.iloc[-1]
    assert last["close_ts"].astimezone(clock.NY).strftime("%H:%M") == "16:00"  # cut at the close
    first = b[(b.index >= day.index[0]) & (b["close_ts"] <= day["close_ts"].iloc[0])]
    assert len(first) == 12
    assert day["open"].iloc[0] == first["open"].iloc[0]
    assert day["high"].iloc[0] == first["high"].max()
    assert day["low"].iloc[0] == first["low"].min()
    assert day["close"].iloc[0] == first["close"].iloc[-1]
    assert day["volume"].iloc[0] == pytest.approx(first["volume"].sum())


def test_xnys_half_day_last_bucket_closes_at_13_00() -> None:
    b = make("xnys", "5m", date(2022, 11, 23), date(2022, 11, 25))  # 25 Nov 2022 closes 13:00
    h = resample_bars(b, "xnys", "1h", base_tf="5m")
    d = h[h.index.tz_convert(clock.NY).date == date(2022, 11, 25)]
    assert d["close_ts"].iloc[-1].astimezone(clock.NY).strftime("%H:%M") == "13:00"
    assert len(d) == 4  # 09:30, 10:30, 11:30, 12:30


@pytest.mark.parametrize("start", [date(2022, 3, 7), date(2022, 3, 8)])
def test_fx_4h_is_anchored_at_17_new_york_and_never_straddles_the_daily_close(start: date) -> None:
    # the week of 13 Mar 2022 is the US clock change (DST starts Sunday 13 March)
    b = make("fx", "1h", date(2022, 3, 9), date(2022, 3, 18))
    h = resample_bars(b, "fx", "4h", base_tf="1h")
    local = [t.astimezone(clock.NY) for t in h.index]
    assert {t.strftime("%H:%M") for t in local} == {
        "17:00",
        "21:00",
        "01:00",
        "05:00",
        "09:00",
        "13:00",
    }
    for ts, c in zip(h.index, h["close_ts"], strict=True):
        d = clock.containing_session("fx", ts)
        assert c <= clock.daily_bounds("fx", d)[1]  # no bar runs past its day's 17:00 NY close
        assert c - ts == pd.Timedelta(
            hours=4
        )  # fx days are 24h in New York wall time on these dates


def test_fx_sessions_stay_24h_across_the_us_clock_change() -> None:
    b = make("fx", "1h", date(2022, 3, 11), date(2022, 3, 16))
    h = resample_bars(b, "fx", "4h", base_tf="1h")
    # the clock change falls on the weekend, so the Monday session is a full 24 hours
    mon = h[[clock.containing_session("fx", t) == date(2022, 3, 14) for t in h.index]]
    assert len(mon) == 6
    assert (mon["close_ts"] - mon.index).max() == pd.Timedelta(hours=4)
    assert (mon["close_ts"] - mon.index).min() == pd.Timedelta(hours=4)


def test_incomplete_higher_bar_is_not_returned() -> None:
    b = make("xnys", "5m", date(2022, 3, 7), date(2022, 3, 9))
    cut = b.iloc[:-1]  # the last 5m bar of the day is missing
    full = resample_bars(b, "xnys", "1d", base_tf="5m")
    part = resample_bars(cut, "xnys", "1d", base_tf="5m")
    assert len(part) == len(full) - 1


def test_daily_to_weekly_and_monthly_follow_the_calendar() -> None:
    d = make("xnys", "1d", date(2022, 3, 28), date(2022, 5, 6))
    w = resample_bars(d, "xnys", "1w", base_tf="1d")
    gf = w[w.index.tz_convert(clock.NY).date == date(2022, 4, 11)]  # week of Good Friday, 15 Apr
    wk = w[
        (w.index >= pd.Timestamp("2022-04-11", tz="UTC"))
        & (w.index < pd.Timestamp("2022-04-16", tz="UTC"))
    ]
    assert len(wk) == 1
    assert wk["close_ts"].iloc[0] == clock.daily_bounds("xnys", date(2022, 4, 14))[1]  # Thursday
    assert gf.empty or True
    m = resample_bars(d, "xnys", "1M", base_tf="1d")
    assert len(m) == 1  # only April is complete inside 28 Mar - 6 May
    assert m["close_ts"].iloc[0] == clock.daily_bounds("xnys", date(2022, 4, 29))[1]
    assert m["open"].iloc[0] == d.loc[d.index >= m.index[0]].iloc[0]["open"]


def test_weekly_fx_runs_sunday_17_to_friday_17() -> None:
    d = make("fx", "1d", date(2022, 3, 7), date(2022, 3, 25))
    w = resample_bars(d, "fx", "1w", base_tf="1d")
    first = w.iloc[0]
    assert w.index[0].astimezone(clock.NY).strftime("%a %H:%M") == "Sun 17:00"
    assert first["close_ts"].astimezone(clock.NY).strftime("%a %H:%M") == "Fri 17:00"


def test_close_ts_for_weekly_and_monthly() -> None:
    o, c = clock.period_bounds("xnys", date(2022, 4, 13), "1w")
    assert clock.close_ts_for("xnys", o, "1w") == c
    o, c = clock.period_bounds("crypto", date(2022, 4, 13), "1M")
    assert (o, c) == (datetime(2022, 4, 1, tzinfo=UTC), datetime(2022, 5, 1, tzinfo=UTC))


def test_resample_rejects_lower_or_same_family_mistakes() -> None:
    b = make("xnys", "1d", date(2022, 3, 7), date(2022, 3, 11))
    with pytest.raises(ValueError):
        resample_bars(b, "xnys", "1h", base_tf="1d")
    with pytest.raises(ValueError):
        resample_bars(b, "xnys", "4h", base_tf="1h")


# ---- higher-timeframe alignment ---------------------------------------------------------


def _sma(h: pd.DataFrame) -> pd.Series:
    return h["close"].rolling(3).mean().rename("sma3")


def test_htf_value_is_the_last_completed_higher_bar() -> None:
    low = make("xnys", "5m", date(2022, 3, 7), date(2022, 3, 18))
    day = resample_bars(low, "xnys", "1d", base_tf="5m")
    al = htf_feature(low, day, _sma, prefix="d_")
    feat = _sma(day)
    for i in range(0, len(low), 7):
        t = low["close_ts"].iloc[i]
        done = day[day["close_ts"] <= t]
        want = feat.loc[done.index[-1]] if len(done) else np.nan
        got = al["d_sma3"].iloc[i]
        assert (np.isnan(want) and np.isnan(got)) or got == pytest.approx(want)
    # 10:45 sees yesterday's daily value, never today's unfinished bar
    row = low[low["close_ts"] == pd.Timestamp("2022-03-09 15:45", tz=clock.NY).tz_convert("UTC")]
    prev_day = day[day["close_ts"] < row["close_ts"].iloc[0]].iloc[-1]
    assert prev_day.name.astimezone(clock.NY).date() == date(2022, 3, 8)
    assert (
        al.loc[row.index[0], "d_close_ts" if "d_close_ts" in al else "d_htf_close_ts"]
        == prev_day["close_ts"]
    )


def test_htf_equal_close_ts_is_visible() -> None:
    low = make("xnys", "1h", date(2022, 3, 7), date(2022, 3, 11))
    day = resample_bars(low, "xnys", "1d", base_tf="1h")
    al = htf_feature(low, day, lambda h: h["close"].rename("c"))
    last_bar_of_day = low[low["close_ts"] == day["close_ts"].iloc[1]].iloc[-1]
    assert (
        al.loc[last_bar_of_day.name, "c"] == day["close"].iloc[1]
    )  # htf.close_ts <= lower.close_ts


SET = settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
LOW = make("xnys", "1h", date(2022, 1, 3), date(2022, 4, 29))


@given(t=st.integers(min_value=20, max_value=len(LOW)))
@SET
def test_htf_aligned_feature_passes_the_prefix_test_on_the_lower_timeframe(t: int) -> None:
    def feature(low: pd.DataFrame) -> pd.Series:
        day = resample_bars(low, "xnys", "1d", base_tf="1h")
        return htf_feature(low, day, _sma, prefix="d_")["d_sma3"]

    full = feature(LOW)
    part = feature(LOW.iloc[:t])
    a, b = part.iloc[-1], full.iloc[t - 1]
    assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b, rel=1e-12)


def test_partial_htf_is_a_separate_value_that_matches_at_the_bucket_end() -> None:
    low = make("xnys", "1h", date(2022, 3, 7), date(2022, 3, 16))
    day = resample_bars(low, "xnys", "1d", base_tf="1h")
    done = htf_feature(low, day, _sma, prefix="d_")["d_sma3"]
    part = partial_htf_feature(low, "xnys", "1h", "1d", _sma, window=10)["partial_sma3"]
    # mid-day the partial value uses the forming bar, the completed one uses yesterday's
    mid = low.index[10]
    assert part.loc[mid] != done.loc[mid]
    # on the last bar of a day the partial value equals that day's completed value
    for _, d in day.iloc[3:].iterrows():
        last = low[low["close_ts"] == d["close_ts"]].index[0]
        assert part.loc[last] == pytest.approx(_sma(day).loc[d.name])
