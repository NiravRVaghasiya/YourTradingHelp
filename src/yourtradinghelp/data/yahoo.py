"""Yahoo adapter on `yfinance` (spec 6.1). Unofficial and rate-limited: back off, retry 3 times.

`yfinance` is a core dependency, imported lazily; tests inject `downloader`, so no network
is touched. Yahoo returns the in-progress bar too: ingest drops it, not this adapter.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any, ClassVar

import pandas as pd

from yourtradinghelp.core.enums import AssetClass
from yourtradinghelp.data.base import RAW_COLUMNS, AdapterError, DataAdapter

log = logging.getLogger(__name__)

_INTERVALS = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1h", "1d": "1d"}
Downloader = Callable[[str, date, date, str], pd.DataFrame]


def to_yahoo_symbol(symbol: str) -> str:
    """FX pairs such as EURUSD are `EURUSD=X` on Yahoo; everything else passes through."""
    return f"{symbol}=X" if re.fullmatch(r"[A-Z]{6}", symbol) else symbol


def parse_yfinance_frame(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """yfinance frame -> raw frame (see data/base.py). Handles MultiIndex columns."""
    if df is None or df.empty:
        return pd.DataFrame(columns=RAW_COLUMNS)
    d = df.copy()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    rename = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
    rename["Adj Close"] = "adj_close"
    d = d.rename(columns=rename)
    for c in ("open", "high", "low", "close", "volume"):
        if c not in d.columns:
            raise AdapterError(f"yahoo frame has no {c!r} column: {list(d.columns)}")
    if "adj_close" not in d.columns:
        d["adj_close"] = float("nan")
    idx = pd.DatetimeIndex(d.index)
    if interval == "1d":
        # labelled by the exchange-local date; drop any timezone and time of day
        ts = idx.tz_localize(None).normalize() if idx.tz is not None else idx.normalize()
    else:
        if idx.tz is None:
            raise AdapterError("yahoo intraday frame without timezone")
        ts = idx.tz_convert("UTC")
    out = d[["open", "high", "low", "close", "adj_close", "volume"]].copy()
    out.insert(0, "ts", ts)
    return out.reset_index(drop=True)


def _yf_download(symbol: str, start: date, end: date, interval: str) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as e:  # pragma: no cover - depends on the optional extra
        raise AdapterError("yfinance is not installed: pip install -e .") from e
    # yfinance `end` is exclusive
    return yf.download(  # type: ignore[no-any-return]
        symbol,
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        interval=interval,
        auto_adjust=False,
        progress=False,
    )


class YahooAdapter(DataAdapter):
    name: ClassVar[str] = "yahoo"
    asset_classes: ClassVar[set[AssetClass]] = {"equity", "etf_index", "fx", "crypto", "commodity"}
    native_intervals: ClassVar[frozenset[str]] = frozenset(_INTERVALS)  # no 4h: fetch builds it

    def __init__(
        self,
        downloader: Downloader | None = None,
        *,
        retries: int = 3,
        sleep: Callable[[float], Any] = time.sleep,
    ) -> None:
        self._download = downloader or _yf_download
        self.retries = retries
        self._sleep = sleep

    def fetch(self, symbol: str, start: date, end: date, interval: str = "1d") -> pd.DataFrame:
        if interval not in _INTERVALS:
            raise AdapterError(f"yahoo does not serve interval {interval!r}")
        ysym = to_yahoo_symbol(symbol)
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                return parse_yfinance_frame(self._download(ysym, start, end, interval), interval)
            except AdapterError:
                raise
            except Exception as e:  # provider errors are heterogeneous
                last = e
                log.warning(
                    "yahoo %s attempt %d/%d failed: %s", symbol, attempt + 1, self.retries, e
                )
                if attempt + 1 < self.retries:
                    self._sleep(2.0**attempt)
        raise AdapterError(f"yahoo {symbol}: failed after {self.retries} attempts: {last}")
