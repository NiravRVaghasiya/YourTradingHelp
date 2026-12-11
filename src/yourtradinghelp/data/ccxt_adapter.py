"""ccxt crypto adapter (spec 6.1): spot bars from public endpoints, no key.

`ccxt` is an optional extra (`pip install ccxt`) imported lazily; tests inject an `exchange`
object with `fetch_ohlcv(symbol, timeframe, since, limit)`, so no network is touched and the
real exchange was never called from this build. Crypto trades every day, so daily bars are
labelled by UTC date and the in-progress bar is dropped by ingest like any other adapter.
Funding rate and open interest (`fetch_funding_rates`) are read through the same exchange object.
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, date, datetime, timedelta
from typing import Any, ClassVar

import pandas as pd

from yourtradinghelp.core.enums import AssetClass
from yourtradinghelp.data.base import RAW_COLUMNS, AdapterError, DataAdapter

log = logging.getLogger(__name__)
INTERVALS = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1h", "4h": "4h", "1d": "1d"}
PAGE = 1000
MAX_PAGES = 200


def to_ccxt_symbol(symbol: str) -> str:
    """`BTC-USD` -> `BTC/USDT` (the deepest quote on most exchanges); `BTC/USDT` passes through."""
    if "/" in symbol:
        return symbol
    base, _, quote = symbol.partition("-")
    if not quote:
        raise AdapterError(f"ccxt cannot serve {symbol!r}: use BASE-USD or BASE/QUOTE")
    return f"{base}/{'USDT' if quote == 'USD' else quote}"


class CcxtAdapter(DataAdapter):
    name: ClassVar[str] = "ccxt"
    asset_classes: ClassVar[set[AssetClass]] = {"crypto"}

    def __init__(self, exchange: Any | None = None, exchange_id: str = "binance") -> None:
        self._ex = exchange
        self.exchange_id = exchange_id

    def _exchange(self) -> Any:
        if self._ex is None:
            try:
                import ccxt
            except ImportError as e:
                raise AdapterError("ccxt is not installed; run: pip install ccxt") from e
            self._ex = getattr(ccxt, self.exchange_id)({"enableRateLimit": True})
        return self._ex

    def fetch(self, symbol: str, start: date, end: date, interval: str = "1d") -> pd.DataFrame:
        if interval not in INTERVALS:
            raise AdapterError(f"ccxt interval {interval!r} not supported")
        sym = to_ccxt_symbol(symbol)
        ex = self._exchange()
        since = int(datetime(start.year, start.month, start.day, tzinfo=UTC).timestamp() * 1000)
        stop = int(
            datetime.combine(end + timedelta(days=1), datetime.min.time(), UTC).timestamp() * 1000
        )
        rows: list[list[float]] = []
        for _ in range(MAX_PAGES):
            try:
                page = ex.fetch_ohlcv(sym, INTERVALS[interval], since, PAGE)
            except Exception as e:
                raise AdapterError(f"ccxt {self.exchange_id} {sym}: {type(e).__name__}: {e}") from e
            if not page:
                break
            rows += [r for r in page if r[0] < stop]
            nxt = int(page[-1][0]) + 1
            if nxt <= since or page[-1][0] >= stop or len(page) < 2:
                break
            since = nxt
            time.sleep(0)  # the exchange object rate-limits itself (enableRateLimit)
        if not rows:
            return pd.DataFrame(columns=RAW_COLUMNS)
        d = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close", "volume"])
        d = d.drop_duplicates("t").sort_values("t")
        ts = pd.to_datetime(d["t"], unit="ms", utc=True)
        if interval == "1d":
            ts = ts.dt.tz_localize(None).dt.normalize()  # labelled by date (data/base.py)
        out = d.assign(ts=ts.to_numpy(), adj_close=float("nan"))[RAW_COLUMNS]
        return out.reset_index(drop=True)

    def fetch_funding_rates(self, symbol: str, limit: int = 100) -> pd.DataFrame:
        """`ts, rate` for a perpetual (`BTC/USDT:USDT`); empty when the exchange lacks it."""
        ex = self._exchange()
        if not getattr(ex, "has", {}).get("fetchFundingRateHistory", False):
            return pd.DataFrame(columns=["ts", "rate"])
        raw = ex.fetch_funding_rate_history(to_ccxt_symbol(symbol) + ":USDT", None, limit)
        return pd.DataFrame(
            {
                "ts": pd.to_datetime([r["timestamp"] for r in raw], unit="ms", utc=True),
                "rate": [float(r["fundingRate"]) for r in raw],
            }
        )
