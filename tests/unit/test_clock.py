from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from yourtradinghelp.core import clock
from yourtradinghelp.core.config import SessionCfg, load_config


def test_xnys_daily_bounds_dst_and_half_day() -> None:
    # winter: open 14:30 UTC, close 21:00 UTC
    o, c = clock.daily_bounds("xnys", date(2024, 1, 3))
    assert (o.hour, o.minute, c.hour) == (14, 30, 21)
    # summer: open 13:30 UTC, close 20:00 UTC
    o, c = clock.daily_bounds("xnys", date(2024, 7, 2))
    assert (o.hour, o.minute, c.hour) == (13, 30, 20)
    # 2024-07-03 is an early close: 13:00 New York = 17:00 UTC
    assert clock.daily_bounds("xnys", date(2024, 7, 3))[1].hour == 17
    # half day (day after Thanksgiving 2024): closes 13:00 New York = 18:00 UTC
    _, c = clock.daily_bounds("xnys", date(2024, 11, 29))
    assert (c.hour, c.minute) == (18, 0)
    # holiday and weekend are not sessions
    assert not clock.is_session_day("xnys", date(2024, 12, 25))
    assert not clock.is_session_day("xnys", date(2024, 1, 6))
    with pytest.raises(ValueError):
        clock.daily_bounds("xnys", date(2024, 12, 25))


def test_fx_daily_bar_runs_sunday_17_to_monday_17_new_york() -> None:
    o, c = clock.daily_bounds("fx", date(2024, 1, 8))  # Monday, winter
    assert o == datetime(2024, 1, 7, 22, 0, tzinfo=UTC)
    assert c == datetime(2024, 1, 8, 22, 0, tzinfo=UTC)
    o, c = clock.daily_bounds("fx", date(2024, 7, 8))  # Monday, summer
    assert o == datetime(2024, 7, 7, 21, 0, tzinfo=UTC)
    assert c == datetime(2024, 7, 8, 21, 0, tzinfo=UTC)
    assert not clock.is_session_day("fx", date(2024, 1, 6))


def test_crypto_and_cme_calendars() -> None:
    o, c = clock.daily_bounds("crypto", date(2024, 1, 6))  # Saturday is a session
    assert (o, c) == (datetime(2024, 1, 6, tzinfo=UTC), datetime(2024, 1, 7, tzinfo=UTC))
    assert clock.is_session_day("cme_globex", date(2024, 1, 3))
    assert not clock.is_session_day("cme_globex", date(2024, 12, 25))  # XNYS holiday (D5)
    assert not clock.is_session_day("cme_globex", date(2024, 1, 6))


def test_dst_changes_utc_close_exactly_one_hour() -> None:
    # US clocks change on 2024-03-10: Friday close 17:00 NY moves 22:00 -> 21:00 UTC
    before = clock.daily_bounds("fx", date(2024, 3, 8))[1]
    after = clock.daily_bounds("fx", date(2024, 3, 11))[1]
    assert before.hour == 22 and after.hour == 21


def test_close_ts_for_daily_and_intraday() -> None:
    o, c = clock.daily_bounds("xnys", date(2024, 1, 3))
    assert clock.close_ts_for("xnys", o, "1d") == c
    # 5m bar at the open, and the last bar of the session
    assert clock.close_ts_for("xnys", o, "5m") == o + timedelta(minutes=5)
    assert clock.close_ts_for("xnys", c - timedelta(minutes=5), "5m") == c
    # a 1h bar starting 15:30 closes 16:30; the one at 20:30 is clipped to 21:00
    assert clock.close_ts_for("xnys", o + timedelta(hours=6), "1h") == c
    with pytest.raises(ValueError):
        clock.close_ts_for("xnys", o, "4h")
    assert clock.close_ts_for("xnys", o, "1w") > c  # weeks arrive in Week 6 (period_bounds)


def test_4h_fx_bars_never_straddle_daily_close() -> None:
    grid = clock.bar_grid("fx", date(2024, 3, 4), date(2024, 3, 15), "4h")
    assert (grid["close_ts"] > grid["ts"]).all()
    closes = {
        clock.daily_bounds("fx", d)[1]
        for d in clock.session_dates("fx", date(2024, 3, 4), date(2024, 3, 15))
    }
    # every daily close is the close of some 4h bar, and no 4h bar spans a daily close
    assert closes <= set(grid["close_ts"])
    for dc in closes:
        assert not ((grid["ts"] < dc) & (grid["close_ts"] > dc)).any()


def test_bar_grid_daily_matches_calendar() -> None:
    g = clock.bar_grid("xnys", date(2024, 1, 1), date(2024, 1, 12), "1d")
    assert len(g) == 9  # Jan 1 holiday; Jan 2-5 and Jan 8-12
    assert g["ts"].dt.tz is not None and str(g["ts"].dt.tz) == "UTC"


def test_sessions_tokyo_london_newyork_across_clock_changes(config_path: Path) -> None:
    cfg = load_config(config_path)
    s = cfg.sessions
    # London: UTC+0 in winter, +1 in summer (EU change on 2024-03-31)
    assert clock.session_window_utc(s["london"], date(2024, 3, 28))[0].hour == 8
    assert clock.session_window_utc(s["london"], date(2024, 4, 2))[0].hour == 7
    # New York 08:00: 13 UTC in winter, 12 UTC after the US change (2024-03-10)
    assert clock.session_window_utc(s["newyork_fx"], date(2024, 3, 8))[0].hour == 13
    assert clock.session_window_utc(s["newyork_fx"], date(2024, 3, 11))[0].hour == 12
    # In the gap (Mar 11 .. Mar 28) London and New York changed on different dates
    assert clock.session_window_utc(s["london"], date(2024, 3, 11))[0].hour == 8
    # Tokyo has no DST
    for d in (date(2024, 1, 10), date(2024, 7, 10)):
        o, c = clock.session_window_utc(s["tokyo"], d)
        assert (o.hour, c.hour) == (0, 9)


def test_session_window_crossing_midnight() -> None:
    o, c = clock.session_window_utc(
        SessionCfg(tz="UTC", open="22:00", close="06:00"), date(2024, 1, 1)
    )
    assert c - o == timedelta(hours=8)


def test_visibility_rule_and_backtest_step() -> None:
    g = clock.bar_grid("xnys", date(2024, 1, 2), date(2024, 1, 10), "1d")
    t = 3
    dt = clock.backtest_decision_time(g["close_ts"].iloc[t].to_pydatetime(), 5)
    vis = clock.visible(g, dt, 5)
    # the step for bar t sees bar t and no later bar
    assert len(vis) == t + 1 and vis["close_ts"].iloc[-1] == g["close_ts"].iloc[t]
    # one second before the close the bar is not visible yet
    early = g["close_ts"].iloc[t].to_pydatetime() + timedelta(seconds=4)
    assert len(clock.visible(g, early, 5)) == t
    with pytest.raises(ValueError):
        clock.visible(g, datetime(2024, 1, 5), 5)


def test_scan_instants_equal_close_plus_delay_and_never_skip_or_repeat(config_path: Path) -> None:
    cfg = load_config(config_path)
    # span the US (2024-03-10) and EU (2024-03-31) clock changes
    g = clock.bar_grid("xnys", date(2024, 3, 1), date(2024, 4, 10), "1d")
    inst = [
        clock.scan_instant(c.to_pydatetime(), "1d", cfg.schedule, cfg.data) for c in g["close_ts"]
    ]
    assert all(
        i - c.to_pydatetime() == timedelta(minutes=30)
        for i, c in zip(inst, g["close_ts"], strict=True)
    )
    assert len(set(inst)) == len(inst) == len(g)
    assert inst == sorted(inst)
    # intraday uses finality_s.intraday
    c0 = g["close_ts"].iloc[0].to_pydatetime()
    assert clock.scan_instant(c0, "5m", cfg.schedule, cfg.data) - c0 == timedelta(seconds=60)
    assert isinstance(pd.Timestamp(inst[0]), pd.Timestamp)
