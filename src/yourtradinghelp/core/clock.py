"""Sessions, calendars and the visibility rule (spec 6.1, 6.2.6, 3.1).

Everything returned is a UTC-aware instant. Wall-clock local times are only used to *build*
an instant (through `zoneinfo`, so DST is handled) and are never stored.

Calendars (`core.enums.Calendar`):
  xnys        regular NYSE session and holidays from `exchange_calendars` (half days included)
  fx          Sunday 17:00 New York to Friday 17:00 New York; a daily bar closes 17:00 New York
  crypto      24/7, days start 00:00 UTC
  cme_globex  Mon-Fri, daily close 17:00 New York, XNYS holidays (D5)

A daily bar is labelled by the session date on which it closes (FX: the Monday bar opens
Sunday 17:00 New York).
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import pandas as pd

if TYPE_CHECKING:
    from yourtradinghelp.core.config import DataCfg, ScheduleCfg, SessionCfg

NY = ZoneInfo("America/New_York")
_FX_CLOSE = time(17, 0)

TF_SECONDS: dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
}
INTRADAY = frozenset(TF_SECONDS)


def utc(y: int, m: int, d: int, hh: int = 0, mm: int = 0) -> datetime:
    return datetime(y, m, d, hh, mm, tzinfo=UTC)


@lru_cache(maxsize=1)
def _xnys() -> Any:
    import exchange_calendars as xcals

    return xcals.get_calendar("XNYS", start="2000-01-01", end="2032-12-31")


def _ny_wall(d: date, t: time) -> datetime:
    """UTC instant of local New York wall-clock `t` on date `d` (DST aware)."""
    return datetime.combine(d, t, tzinfo=NY).astimezone(UTC)


def is_session_day(calendar: str, d: date) -> bool:
    if calendar == "xnys":
        return bool(_xnys().is_session(pd.Timestamp(d)))
    if calendar == "fx":
        return d.weekday() < 5
    if calendar == "crypto":
        return True
    if calendar == "cme_globex":
        return d.weekday() < 5 and bool(_xnys().is_session(pd.Timestamp(d)))
    raise ValueError(f"unknown calendar {calendar!r}")


def daily_bounds(calendar: str, d: date) -> tuple[datetime, datetime]:
    """(open, close) UTC instants of the daily bar labelled with session date `d`."""
    if not is_session_day(calendar, d):
        raise ValueError(f"{d} is not a {calendar} session")
    if calendar == "xnys":
        c = _xnys()
        ts = pd.Timestamp(d)
        return (
            c.session_open(ts).to_pydatetime().astimezone(UTC),
            c.session_close(ts).to_pydatetime().astimezone(UTC),
        )
    if calendar in ("fx", "cme_globex"):
        return _ny_wall(d - timedelta(days=1), _FX_CLOSE), _ny_wall(d, _FX_CLOSE)
    start = datetime.combine(d, time(0), tzinfo=UTC)
    return start, start + timedelta(days=1)


def session_date_of(calendar: str, ts: datetime) -> date:
    """Session date of a daily bar from its UTC open instant."""
    if ts.tzinfo is None:
        raise ValueError("naive datetime")
    if calendar == "xnys":
        return ts.astimezone(NY).date()
    if calendar in ("fx", "cme_globex"):
        return ts.astimezone(NY).date() + timedelta(days=1)
    return ts.astimezone(UTC).date()


def containing_session(calendar: str, ts: datetime) -> date:
    """Session date whose daily bar contains the instant `ts` (open <= ts < close)."""
    local = ts.astimezone(NY)
    if calendar == "xnys":
        d = local.date()
    elif calendar in ("fx", "cme_globex"):
        d = local.date() + (timedelta(days=1) if local.time() >= _FX_CLOSE else timedelta(0))
    else:
        d = ts.astimezone(UTC).date()
    o, c = daily_bounds(calendar, d)  # raises when d is not a session
    if not (o <= ts.astimezone(UTC) < c):
        raise ValueError(f"{ts} is outside the {calendar} session of {d}")
    return d


def period_bounds(calendar: str, d: date, timeframe: str) -> tuple[datetime, datetime]:
    """(open, close) UTC instants of the weekly (`1w`, Monday to Sunday) or monthly (`1M`) bar
    holding session date `d`: from the first session's open to the last session's close."""
    if timeframe == "1w":
        first = d - timedelta(days=d.weekday())
        last = first + timedelta(days=6)
    elif timeframe == "1M":
        first = d.replace(day=1)
        last = (first + timedelta(days=32)).replace(day=1) - timedelta(days=1)
    else:
        raise ValueError(f"period_bounds handles 1w and 1M, not {timeframe!r}")
    days = session_dates(calendar, first, last)
    if not days:
        raise ValueError(f"no {calendar} session between {first} and {last}")
    return daily_bounds(calendar, days[0])[0], daily_bounds(calendar, days[-1])[1]


def session_keys(calendar: str, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Vectorised session date (naive midnight) of the daily bar that contains each instant.

    FX and `cme_globex` sessions run 17:00 to 17:00 New York, so adding 7 hours moves an
    instant after the close onto the next date; XNYS uses the New York date; crypto the UTC date.
    """
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        raise ValueError("naive index")
    if calendar == "xnys":
        return pd.DatetimeIndex(idx.tz_convert(NY).tz_localize(None).normalize())
    if calendar in ("fx", "cme_globex"):
        return pd.DatetimeIndex(
            (idx.tz_convert(NY).tz_localize(None) + pd.Timedelta(hours=7)).normalize()
        )
    if calendar == "crypto":
        return pd.DatetimeIndex(idx.tz_convert("UTC").tz_localize(None).normalize())
    raise ValueError(f"unknown calendar {calendar!r}")


def session_flags(calendar: str, ts: pd.DatetimeIndex, close_ts: pd.Series) -> pd.DataFrame:
    """Per bar: `session_date`, `k` (0-based position inside its session among the rows given)
    and `last` (True when the bar closes at its session's close)."""
    keys = session_keys(calendar, ts)
    out = pd.DataFrame({"session_date": keys}, index=ts)
    out["k"] = out.groupby("session_date").cumcount()
    closes = {
        d: daily_bounds(calendar, d.date())[1]
        for d in keys.unique()
        if is_session_day(calendar, d.date())
    }
    want = pd.Series([closes.get(d) for d in keys], index=ts)
    out["last"] = (
        pd.to_datetime(want, utc=True) == pd.to_datetime(close_ts.to_numpy(), utc=True)
    ).to_numpy()
    return out


def close_ts_for(calendar: str, ts: datetime, timeframe: str) -> datetime:
    """UTC instant a bar opened at `ts` becomes final (spec G2: joins use close_ts)."""
    if timeframe in ("1w", "1M"):
        return period_bounds(calendar, session_date_of(calendar, ts), timeframe)[1]
    if timeframe == "1d":
        return daily_bounds(calendar, session_date_of(calendar, ts))[1]
    if timeframe in INTRADAY:
        if timeframe == "4h" and calendar == "xnys":
            raise ValueError("no 4h bars for xnys by default (spec 6.2.6)")
        d = containing_session(calendar, ts)
        _, session_close = daily_bounds(calendar, d)
        return min(ts.astimezone(UTC) + timedelta(seconds=TF_SECONDS[timeframe]), session_close)
    raise NotImplementedError(
        f"close_ts for timeframe {timeframe!r} arrives with resampling (Week 2)"
    )


def session_dates(calendar: str, start: date, end: date) -> list[date]:
    if calendar == "xnys":
        s = _xnys().sessions_in_range(pd.Timestamp(start), pd.Timestamp(end))
        return [t.date() for t in s]
    out: list[date] = []
    d = start
    while d <= end:
        if is_session_day(calendar, d):
            out.append(d)
        d += timedelta(days=1)
    return out


def daily_grid(calendar: str, start: date, end: date) -> pd.DataFrame:
    """Daily bars for session dates start..end: columns `session_date`, `ts`, `close_ts` (UTC)."""
    if calendar == "xnys":
        sch = _xnys().schedule.loc[pd.Timestamp(start) : pd.Timestamp(end)]
        out = pd.DataFrame(
            {
                "session_date": [t.date() for t in sch.index],
                "ts": pd.to_datetime(sch["open"].to_numpy(), utc=True),
                "close_ts": pd.to_datetime(sch["close"].to_numpy(), utc=True),
            }
        )
        return out
    rows = [(d, *daily_bounds(calendar, d)) for d in session_dates(calendar, start, end)]
    out = pd.DataFrame(rows, columns=["session_date", "ts", "close_ts"])
    out["ts"] = pd.to_datetime(out["ts"], utc=True)
    out["close_ts"] = pd.to_datetime(out["close_ts"], utc=True)
    return out


def bar_grid(calendar: str, start: date, end: date, timeframe: str) -> pd.DataFrame:
    """All bars (UTC `ts`, `close_ts`) for session dates start..end inclusive."""
    if timeframe == "4h" and calendar == "xnys":
        raise ValueError("no 4h bars for xnys by default (spec 6.2.6)")
    if timeframe not in INTRADAY and timeframe != "1d":
        raise NotImplementedError(f"bar grid for {timeframe!r} arrives with resampling (Week 2)")
    days = daily_grid(calendar, start, end)
    if timeframe == "1d":
        return days[["ts", "close_ts"]].reset_index(drop=True)
    step = timedelta(seconds=TF_SECONDS[timeframe])
    rows: list[tuple[datetime, datetime]] = []
    for o, c in zip(days["ts"].tolist(), days["close_ts"].tolist(), strict=True):
        t = o
        while t < c:
            rows.append((t, min(t + step, c)))
            t += step
    df = pd.DataFrame(rows, columns=["ts", "close_ts"])
    for col in ("ts", "close_ts"):
        df[col] = pd.to_datetime(df[col], utc=True)
    return df


def session_window_utc(cfg: SessionCfg, d: date) -> tuple[datetime, datetime]:
    """UTC window of a named FX/crypto session (Tokyo, London, New York) on local date `d`."""
    tz = ZoneInfo(cfg.tz)
    oh, om = (int(x) for x in cfg.open.split(":"))
    ch, cm = (int(x) for x in cfg.close.split(":"))
    o = datetime.combine(d, time(oh, om), tzinfo=tz).astimezone(UTC)
    c_date = d if (ch, cm) > (oh, om) else d + timedelta(days=1)
    c = datetime.combine(c_date, time(ch, cm), tzinfo=tz).astimezone(UTC)
    return o, c


def scan_instant(
    close_ts: datetime, timeframe: str, schedule: ScheduleCfg, data: DataCfg
) -> datetime:
    """Scheduled UTC instant of a scan (spec 3.1, D6): never a local wall-clock time."""
    if close_ts.tzinfo is None:
        raise ValueError("naive datetime")
    if timeframe in INTRADAY and timeframe != "4h":
        return close_ts.astimezone(UTC) + timedelta(seconds=data.finality_s.intraday)
    return close_ts.astimezone(UTC) + timedelta(minutes=schedule.scan_delay_min)


def backtest_decision_time(close_ts: datetime, latency_s: int) -> datetime:
    """Decision time of the backtest step for the bar closing at `close_ts` (spec 6.1)."""
    return close_ts + timedelta(seconds=latency_s)


def visible(df: pd.DataFrame, decision_time: datetime, latency_s: int) -> pd.DataFrame:
    """Rows a step may see: `close_ts <= decision_time - latency_s` (completed bars only)."""
    if decision_time.tzinfo is None:
        raise ValueError("naive datetime")
    limit = pd.Timestamp(decision_time - timedelta(seconds=latency_s))
    return df[df["close_ts"] <= limit]
