"""Stooq adapter: free daily CSV, used as the fallback (spec 6.1).

Stooq prices are split-adjusted but carry no separate adjusted close, so `adj_close` is NaN
(treated as factor 1). `http_get` is injectable so tests never touch the network.
"""

from __future__ import annotations

import io
import logging
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import date
from typing import Any, ClassVar

import pandas as pd

from yourtradinghelp.core.enums import AssetClass
from yourtradinghelp.data.base import RAW_COLUMNS, AdapterError, DataAdapter

log = logging.getLogger(__name__)
URL = "https://stooq.com/q/d/l/?s={sym}&i=d&d1={d1}&d2={d2}"


def to_stooq_symbol(symbol: str) -> str:
    """US stocks/ETFs get `.us`; indices (`^SPX`) are lower-cased. Other markets are unsupported."""
    if symbol.startswith("^"):
        return symbol.lower()
    if re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,9}", symbol) and not symbol.endswith("-USD"):
        return f"{symbol.lower().replace('-', '.')}.us"
    raise AdapterError(f"stooq cannot serve {symbol!r}")


def _default_get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "YourTradingHelp research tool"})
    with urllib.request.urlopen(req, timeout=20) as r:  # noqa: S310 - fixed https host
        return r.read().decode("utf-8")  # type: ignore[no-any-return]


def parse_stooq_csv(text: str) -> pd.DataFrame:
    t = text.strip()
    if t.startswith("<"):  # since 2026 an automated request can get a JavaScript bot check
        raise AdapterError(
            "stooq answered with a web page (bot check), not CSV; use another source"
        )
    if not t or t.lower().startswith("no data") or "Date" not in t.splitlines()[0]:
        return pd.DataFrame(columns=RAW_COLUMNS)
    d = pd.read_csv(io.StringIO(t))
    d.columns = [c.strip().lower() for c in d.columns]
    if "volume" not in d.columns:  # indices have no volume column
        d["volume"] = 0.0
    out = pd.DataFrame(
        {
            "ts": pd.to_datetime(d["date"]).dt.normalize(),
            "open": d["open"],
            "high": d["high"],
            "low": d["low"],
            "close": d["close"],
            "adj_close": float("nan"),
            "volume": d["volume"],
        }
    )
    return out.sort_values("ts").reset_index(drop=True)


class StooqAdapter(DataAdapter):
    name: ClassVar[str] = "stooq"
    asset_classes: ClassVar[set[AssetClass]] = {"equity", "etf_index"}

    def __init__(
        self,
        http_get: Callable[[str], str] | None = None,
        *,
        retries: int = 3,
        sleep: Callable[[float], Any] = time.sleep,
    ) -> None:
        self._get = http_get or _default_get
        self.retries = retries
        self._sleep = sleep

    def fetch(self, symbol: str, start: date, end: date, interval: str = "1d") -> pd.DataFrame:
        if interval != "1d":
            raise AdapterError("stooq serves daily bars only")
        url = URL.format(
            sym=to_stooq_symbol(symbol), d1=start.strftime("%Y%m%d"), d2=end.strftime("%Y%m%d")
        )
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                return parse_stooq_csv(self._get(url))
            except (OSError, urllib.error.URLError, ValueError, KeyError) as e:
                last = e
                log.warning(
                    "stooq %s attempt %d/%d failed: %s", symbol, attempt + 1, self.retries, e
                )
                if attempt + 1 < self.retries:
                    self._sleep(2.0**attempt)
        raise AdapterError(f"stooq {symbol}: failed after {self.retries} attempts: {last}")
