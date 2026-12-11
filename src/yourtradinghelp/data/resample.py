"""Session-aware resampling to higher timeframes (spec 6.2.6).

Buckets follow the calendar, not the clock:
  * intraday targets are anchored at the session's open (XNYS 09:30 New York, FX and
    `cme_globex` 17:00 New York, crypto 00:00 UTC), and the last bucket of a session is cut at
    the session's close, so a 4h FX bar never straddles the daily close and a 1h XNYS bar runs
    09:30-10:30;
  * `1d` is the calendar's daily bar, `1w` Monday to Sunday sessions, `1M` the calendar month.
Only **completed** buckets are returned: the first base bar must open at the bucket's open and
the last must close at the bucket's close, so the in-progress higher bar is never exposed
(spec 6.2.6, the higher-timeframe rule).
"""

from __future__ import annotations

import pandas as pd

from yourtradinghelp.core import clock

INTRADAY_SECONDS = clock.TF_SECONDS


def _bucket_table(calendar: str, ts: pd.DatetimeIndex, tf: str) -> pd.DataFrame:
    """Per base bar: `bucket_open` and `bucket_close` (UTC) of the higher bar it belongs to."""
    keys = clock.session_keys(calendar, ts)
    uniq = [d for d in keys.unique() if clock.is_session_day(calendar, d.date())]
    if tf in ("1w", "1M"):
        bounds = {d: clock.period_bounds(calendar, d.date(), tf) for d in uniq}
    else:
        bounds = {d: clock.daily_bounds(calendar, d.date()) for d in uniq}
    o = pd.Series([bounds[d][0] if d in bounds else pd.NaT for d in keys], index=ts)
    c = pd.Series([bounds[d][1] if d in bounds else pd.NaT for d in keys], index=ts)
    o, c = pd.to_datetime(o, utc=True), pd.to_datetime(c, utc=True)
    if tf in INTRADAY_SECONDS:
        step = pd.Timedelta(seconds=INTRADAY_SECONDS[tf])
        sess_open = pd.Series(
            [clock.daily_bounds(calendar, d.date())[0] if d in bounds else pd.NaT for d in keys],
            index=ts,
        )
        sess_open = pd.to_datetime(sess_open, utc=True)
        k = ((pd.Series(ts, index=ts) - sess_open) // step).astype("Int64")
        o = sess_open + k * step
        c = pd.concat([o + step, c], axis=1).min(axis=1)  # the last bucket stops at the close
    return pd.DataFrame({"bucket_open": o.to_numpy(), "bucket_close": c.to_numpy()}, index=ts)


def resample_bars(bars: pd.DataFrame, calendar: str, tf: str, *, base_tf: str) -> pd.DataFrame:
    """Aggregate `bars` (indexed by UTC open `ts`, with `close_ts`) into completed `tf` bars.

    Returns the same columns as `Store.read_bars` for the columns present in `bars`.
    """
    if tf == base_tf:
        return bars.copy()
    order = ["1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w", "1M"]
    if order.index(tf) <= order.index(base_tf):
        raise ValueError(f"cannot resample {base_tf} to {tf}: not a higher timeframe")
    if tf in INTRADAY_SECONDS and base_tf in INTRADAY_SECONDS:
        if INTRADAY_SECONDS[tf] % INTRADAY_SECONDS[base_tf]:
            raise ValueError(f"{tf} is not a multiple of {base_tf}")
    if tf == "4h" and calendar == "xnys":
        raise ValueError("no 4h bars for xnys by default (spec 6.2.6)")
    if bars.empty:
        return bars.iloc[0:0].copy()
    tbl = _bucket_table(calendar, pd.DatetimeIndex(bars.index), tf)
    d = bars.copy()
    d["_o"], d["_c"] = tbl["bucket_open"], tbl["bucket_close"]
    d = d[d["_o"].notna()]
    g = d.groupby("_o", sort=True)
    agg: dict[str, tuple[str, str]] = {
        "open": ("open", "first"),
        "high": ("high", "max"),
        "low": ("low", "min"),
        "close": ("close", "last"),
        "volume": ("volume", "sum"),
        "close_ts": ("close_ts", "last"),
        "first_ts": ("close_ts", "first"),
        "bucket_close": ("_c", "first"),
    }
    for extra, how in (("adj_close", "last"), ("fetched_at", "max"), ("is_final", "all")):
        if extra in d.columns:
            agg[extra] = (extra, how)
    for const in ("symbol", "source", "session", "volume_kind"):
        if const in d.columns:
            agg[const] = (const, "first")
    out = g.agg(**agg)
    # complete = the first base bar opens the bucket and the last one closes it
    first_bar_open = pd.Series(d.index, index=d.index).groupby(d["_o"]).first()
    complete = (out["close_ts"] == out["bucket_close"]) & (first_bar_open == out.index)
    out = out[complete].drop(columns=["first_ts", "bucket_close"])
    out.index = pd.DatetimeIndex(out.index, name="ts")
    out["close_ts"] = pd.to_datetime(out["close_ts"], utc=True)
    out.insert(0, "timeframe", tf)
    out["ts"] = out.index
    return out
