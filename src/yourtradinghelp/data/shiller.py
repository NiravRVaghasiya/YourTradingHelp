"""Shiller CAPE (spec 6.1 `shiller`, pack I): monthly cyclically adjusted P/E from Robert Shiller's
public data (`ie_data.xls`).

The spreadsheet is a binary format that needs an extra reader, so this parser takes the CSV text of
its data sheet: save the sheet as CSV, or pass any CSV with the columns `Date` (Shiller's
`YYYY.MM`, so `2022.10` is October and `2022.1` would be misread: keep the two decimals) and
`CAPE`. Rows without a CAPE (the latest months have none) are skipped.

A month's value is available `lag_days` after the month ends (default 30): the site is updated
after month end, and the sheet's current-month figures are revised, so a conservative lag keeps
backtests from seeing a number before it existed. History is **not point-in-time**: the lag is an\napproximation, not the real publication date of each month (unlike the FRED rule, a first-fetch\nfloor would hide the whole history). The real download was never run from this build.
"""

from __future__ import annotations

import io
import math

import pandas as pd

from yourtradinghelp.data.context import store_series
from yourtradinghelp.data.store import Store


def parse_shiller(text: str, *, lag_days: int = 30) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text), dtype=str)
    cols = {c.strip().lower(): c for c in df.columns}
    if "date" not in cols or "cape" not in cols:
        raise ValueError("Shiller CSV needs the columns 'Date' and 'CAPE'")
    rows = []
    for d, v in zip(df[cols["date"]], df[cols["cape"]], strict=True):
        try:
            cape = float(v)
            year, frac = str(d).strip().split(".")
            month = int(frac.ljust(2, "0")[:2])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(cape) or not 1 <= month <= 12:
            continue
        ts = pd.Timestamp(year=int(year), month=month, day=1)
        avail = ts + pd.offsets.MonthEnd(0) + pd.Timedelta(days=lag_days)
        rows.append({"ts": ts, "value": cape, "published_at": ts, "available_from": avail})
    return pd.DataFrame(rows, columns=["ts", "value", "published_at", "available_from"])


def store_shiller(store: Store, text: str, *, lag_days: int = 30) -> int:
    """Store the series as `CAPE` (read by the `shiller_cape` indicator through the context)."""
    return store_series(store, "CAPE", parse_shiller(text, lag_days=lag_days))
