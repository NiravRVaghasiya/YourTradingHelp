"""Scan, scheduler and `bar.new` on 4h and intraday profiles (Week 6 hand-off 2, day 34)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from yourtradinghelp.core.config import Finality, load_config
from yourtradinghelp.data.ingest import normalize_bars
from yourtradinghelp.data.store import Store
from yourtradinghelp.data.synthetic import SyntheticAdapter
from yourtradinghelp.pipeline import new_bar_events
from yourtradinghelp.profiles.loader import load_profiles
from yourtradinghelp.scan import next_scan_instants, run_scan, scan_instants_between
from yourtradinghelp.scheduler import Scheduler, due

ROOT = Path(__file__).resolve().parents[2]
CFG = load_config(ROOT / "config" / "yourtradinghelp.yaml")
PROFILES = load_profiles(ROOT / "config" / "profiles.yaml")
NY = "America/New_York"


def test_fx_4h_scans_follow_the_17_00_new_york_grid_across_the_clock_change() -> None:
    p = PROFILES["swing_fx"]
    winter = next_scan_instants(p, CFG, datetime(2024, 3, 5, 0, 0, tzinfo=UTC), count=6)
    closes = [c.astimezone(pd.Timestamp(0, tz=NY).tz).hour for c, _ in winter]
    assert sorted(set(closes)) == [1, 5, 9, 13, 17, 21]  # 4h buckets anchored at 17:00 New York
    for c, i in winter:
        assert i == c + timedelta(minutes=CFG.schedule.scan_delay_min)
    summer = next_scan_instants(p, CFG, datetime(2024, 3, 12, 0, 0, tzinfo=UTC), count=6)
    assert {c.astimezone(pd.Timestamp(0, tz=NY).tz).hour for c, _ in summer} == set(closes)
    assert {c.hour for c, _ in summer} != {c.hour for c, _ in winter}  # UTC moves, NY does not


def test_equity_5m_scans_stay_inside_the_session_and_use_intraday_finality() -> None:
    p = PROFILES["day_equity"]
    got = scan_instants_between(
        p, CFG, datetime(2024, 3, 1, 14, 0, tzinfo=UTC), datetime(2024, 3, 1, 22, 0, tzinfo=UTC)
    )
    assert len(got) == 78  # 6.5 hours of 5-minute bars
    assert got[0][0] == datetime(2024, 3, 1, 14, 35, tzinfo=UTC)
    assert got[-1][0] == datetime(2024, 3, 1, 21, 0, tzinfo=UTC)
    fin = CFG.data.finality_s.intraday
    assert all(i - c == timedelta(seconds=fin) for c, i in got)
    weekend = scan_instants_between(
        p, CFG, datetime(2024, 3, 2, 0, 0, tzinfo=UTC), datetime(2024, 3, 4, 0, 0, tzinfo=UTC)
    )
    assert weekend == []


def test_half_day_ends_at_13_00() -> None:
    p = PROFILES["day_equity"]
    got = scan_instants_between(
        p, CFG, datetime(2024, 11, 29, 14, 0, tzinfo=UTC), datetime(2024, 11, 29, 23, 0, tzinfo=UTC)
    )
    assert got[-1][0] == datetime(2024, 11, 29, 18, 0, tzinfo=UTC)  # 13:00 New York


def test_daily_profile_schedule_is_unchanged() -> None:
    p = PROFILES["swing_equity"]
    got = next_scan_instants(p, CFG, datetime(2024, 3, 6, 12, 0, tzinfo=UTC), count=3)
    assert [c.date().isoformat() for c, _ in got] == ["2024-03-06", "2024-03-07", "2024-03-08"]


def _store_bars(st: Store, symbol: str, tf: str, cal: str, start: str, end: str, seed: int) -> None:
    raw = SyntheticAdapter(seed=seed, calendar_of=lambda _s: cal).fetch(
        symbol, pd.Timestamp(start).date(), pd.Timestamp(end).date(), tf
    )
    bars, _ = normalize_bars(
        raw, symbol=symbol, timeframe=tf, source="synthetic", calendar=cal,
        fetched_at=datetime(2030, 1, 1, tzinfo=UTC), finality=Finality(),
    )  # fmt: skip
    st.upsert_bars(bars)


def test_scheduler_catches_up_the_latest_missed_4h_bar_once(tmp_path: Path) -> None:
    p = PROFILES["swing_fx"]
    cfg = CFG.model_copy(deep=True)
    cfg.profiles.active = ["swing_fx"]
    ran: list[datetime] = []
    with Store.open(tmp_path) as st:
        now = datetime(2024, 3, 6, 15, 0, tzinfo=UTC)
        close = due(p, cfg, now, st)
        assert close is not None and close <= now
        s = Scheduler(st, cfg, {p.id: p}, lambda _p, c: ran.append(c))
        s.tick(now)
        s.tick(now)
        assert ran == [close]  # handed over once in this process


def test_scan_runs_on_a_4h_profile_and_emits_bar_new(tmp_path: Path) -> None:
    p = PROFILES["swing_fx"]
    cfg = CFG.model_copy(deep=True)
    cfg.data.primary, cfg.data.fallback = "synthetic", None
    with Store.open(tmp_path) as st:
        _store_bars(st, "EURUSD", "4h", "fx", "2022-01-03", "2024-03-01", 3)
        now = datetime(2024, 3, 2, 0, 0, tzinfo=UTC)
        res = run_scan(st, cfg, p, symbols=["EURUSD"], now=now)
        assert res.status == "done" and len(res.signals) == 1
        assert res.signals[0].timeframe == "4h"
        assert res.bar_close_ts <= now
        ev = new_bar_events(st, cfg, p, ["EURUSD"], now)
    assert ev[0]["symbol"] == "EURUSD" and ev[0]["timeframe"] == "4h" and ev[0]["final"] is True
    assert pd.Timestamp(ev[0]["close_ts"]) == pd.Timestamp(res.bar_close_ts)


@pytest.mark.parametrize("pid", ["swing_crypto", "day_equity"])
def test_scan_on_other_new_profiles(tmp_path: Path, pid: str) -> None:
    p = PROFILES[pid]
    cfg = CFG.model_copy(deep=True)
    cfg.data.primary, cfg.data.fallback = "synthetic", None
    sym, cal, a, b = (
        ("BTC-USD", "crypto", "2023-06-01", "2024-02-28")
        if pid == "swing_crypto"
        else ("SPY", "xnys", "2024-01-02", "2024-02-28")
    )
    with Store.open(tmp_path) as st:
        _store_bars(st, sym, p.timeframe, cal, a, b, 5)
        res = run_scan(st, cfg, p, symbols=[sym], now=datetime(2024, 3, 1, tzinfo=UTC))
    assert res.status == "done" and res.signals and res.signals[0].timeframe == p.timeframe
