"""Ingest: raw provider frame -> validated `bars` rows (spec 6.1).

* maps provider timestamps to the UTC open and `close_ts` of the symbol's calendar;
* drops the in-progress bar (`close_ts > fetched_at`), so a scan only sees closed bars;
* sets `fetched_at` and `is_final = fetched_at >= close_ts + finality_s` (D4);
* validates: no negative or missing prices, `high >= max(open, close)`,
  `low <= min(open, close)`, no duplicate timestamps, and warns on gaps over 5 trading days.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Literal

import pandas as pd

from yourtradinghelp.core import clock
from yourtradinghelp.core.config import Finality
from yourtradinghelp.data.base import RAW_COLUMNS

log = logging.getLogger(__name__)

GAP_WARN_TRADING_DAYS = 5
_DAILY_FINALITY_TF = {"1d", "4h", "1w", "1M"}


class IngestError(ValueError):
    """The raw frame violates the bar rules and `on_invalid='raise'`."""


def finality_seconds(timeframe: str, finality: Finality) -> int:
    return finality.daily_and_4h if timeframe in _DAILY_FINALITY_TF else finality.intraday


def normalize_bars(
    raw: pd.DataFrame,
    *,
    symbol: str,
    timeframe: str,
    source: str,
    calendar: str,
    fetched_at: datetime,
    finality: Finality,
    on_invalid: Literal["raise", "drop"] = "raise",
) -> tuple[pd.DataFrame, list[str]]:
    """Return (bars frame with BAR_COLUMNS, warnings)."""
    if fetched_at.tzinfo is None:
        raise ValueError("naive fetched_at")
    warnings: list[str] = []
    missing = set(RAW_COLUMNS) - set(raw.columns)
    if missing:
        raise IngestError(f"{symbol}: raw frame missing columns {sorted(missing)}")
    df = raw[RAW_COLUMNS].copy()
    if df.empty:
        return _frame(df, symbol, timeframe, source, calendar, fetched_at, finality), warnings

    # rows that are entirely empty (holidays in some feeds) are dropped, partial ones are errors
    price_cols = ["open", "high", "low", "close"]
    all_nan = df[price_cols].isna().all(axis=1)
    if all_nan.any():
        warnings.append(f"{symbol}: dropped {int(all_nan.sum())} empty rows")
        df = df[~all_nan]

    df, w = _map_timestamps(df, symbol, timeframe, calendar)
    warnings += w

    # in-progress bar: not closed when it was fetched
    in_progress = df["close_ts"] > pd.Timestamp(fetched_at)
    if in_progress.any():
        df = df[~in_progress]

    df, w = _validate(df, symbol, on_invalid)
    warnings += w
    df = df.sort_values("ts").reset_index(drop=True)
    warnings += _gap_warnings(df, symbol, timeframe, calendar)

    out = _frame(df, symbol, timeframe, source, calendar, fetched_at, finality)
    for msg in warnings:
        log.warning(msg)
    return out, warnings


def _map_timestamps(
    df: pd.DataFrame, symbol: str, timeframe: str, calendar: str
) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    ts = pd.to_datetime(df["ts"])
    out = df.copy()
    if timeframe == "1d":
        # provider daily bars are labelled by session date
        days = (
            ts.dt.tz_convert("UTC").dt.tz_localize(None) if ts.dt.tz is not None else ts
        ).dt.normalize()
        grid = clock.daily_grid(calendar, days.min().date(), days.max().date())
        grid.index = pd.to_datetime(grid["session_date"])
        out["ts"] = grid["ts"].reindex(days).to_numpy()
        out["close_ts"] = grid["close_ts"].reindex(days).to_numpy()
        keep = out["ts"].notna()
    else:
        if ts.dt.tz is None:
            raise IngestError(f"{symbol}: intraday timestamps must be UTC-aware")
        opens, closes, ok = [], [], []
        for t in ts.dt.tz_convert("UTC"):
            o = t.to_pydatetime()
            try:
                closes.append(clock.close_ts_for(calendar, o, timeframe))
                opens.append(o)
                ok.append(True)
            except ValueError:
                closes.append(o)
                opens.append(o)
                ok.append(False)
        out["ts"] = pd.to_datetime(opens, utc=True)
        out["close_ts"] = pd.to_datetime(closes, utc=True)
        keep = pd.Series(ok, index=out.index)
    skipped = int((~keep).sum())
    if skipped:
        warnings.append(f"{symbol}: dropped {skipped} bars outside the {calendar} sessions")
    out = out[keep].reset_index(drop=True)
    out["ts"] = pd.to_datetime(out["ts"], utc=True)
    out["close_ts"] = pd.to_datetime(out["close_ts"], utc=True)
    return out, warnings


def _validate(df: pd.DataFrame, symbol: str, on_invalid: str) -> tuple[pd.DataFrame, list[str]]:
    if df.empty:
        return df, []
    o, h, lo, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    prices = df[["open", "high", "low", "close"]]
    bad = prices.isna().any(axis=1) | (prices < 0).any(axis=1) | (v.fillna(0) < 0)
    bad |= (h < pd.concat([o, c], axis=1).max(axis=1)) | (
        lo > pd.concat([o, c], axis=1).min(axis=1)
    )
    bad |= df["adj_close"].notna() & (df["adj_close"] <= 0)
    dup = df.duplicated("ts", keep=False)
    if dup.any():
        raise IngestError(f"{symbol}: duplicate timestamps, e.g. {df.loc[dup, 'ts'].iloc[0]}")
    if bad.any():
        sample = df.loc[bad, "ts"].iloc[0]
        if on_invalid == "raise":
            raise IngestError(f"{symbol}: {int(bad.sum())} invalid bars (first at {sample})")
        return df[~bad], [f"{symbol}: dropped {int(bad.sum())} invalid bars (first at {sample})"]
    return df, []


def _gap_warnings(df: pd.DataFrame, symbol: str, timeframe: str, calendar: str) -> list[str]:
    if timeframe != "1d" or len(df) < 2:
        return []
    out: list[str] = []
    ts = df["ts"]
    prev = ts.shift(1)
    wide = (ts - prev) > timedelta(days=GAP_WARN_TRADING_DAYS + 2)  # cheap prefilter
    for i in df.index[wide.fillna(False)]:
        a, b = prev[i].date(), ts[i].date()
        sessions = clock.session_dates(calendar, a + timedelta(days=1), b - timedelta(days=1))
        if len(sessions) > GAP_WARN_TRADING_DAYS:
            out.append(f"{symbol}: gap of {len(sessions)} trading days between {a} and {b}")
    return out


def _frame(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    source: str,
    calendar: str,
    fetched_at: datetime,
    finality: Finality,
) -> pd.DataFrame:
    fin = timedelta(seconds=finality_seconds(timeframe, finality))
    out = pd.DataFrame(
        {
            "symbol": symbol,
            "timeframe": timeframe,
            "ts": df.get("ts", pd.Series(dtype="datetime64[ns, UTC]")),
            "close_ts": df.get("close_ts", pd.Series(dtype="datetime64[ns, UTC]")),
            "session": "regular" if calendar in ("xnys",) else "24h",
            "source": source,
            "open": df["open"].astype(float),
            "high": df["high"].astype(float),
            "low": df["low"].astype(float),
            "close": df["close"].astype(float),
            "adj_close": df["adj_close"].astype(float),
            "volume": df["volume"].fillna(0).astype(float),
            "volume_kind": "tick" if calendar == "fx" else "real",
            "fetched_at": pd.Timestamp(fetched_at),
        }
    )
    out["is_final"] = out["fetched_at"] >= out["close_ts"] + fin
    return out.reset_index(drop=True)
