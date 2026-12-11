"""DataAdapter ABC (spec 6.1).

`fetch` returns a *raw* frame with columns
`ts, open, high, low, close, adj_close, volume`:
  * interval `1d`: `ts` is the session date (naive midnight timestamp), because providers
    label daily bars by date; `data.ingest` maps it to the real UTC open and `close_ts`.
  * intraday: `ts` is the UTC-aware bar open instant.
Adapters know nothing about finality: they may return the in-progress bar, and ingest drops it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date
from typing import ClassVar

import pandas as pd

from yourtradinghelp.core.enums import AssetClass

RAW_COLUMNS = ["ts", "open", "high", "low", "close", "adj_close", "volume"]


class DataAdapter(ABC):
    name: ClassVar[str]
    asset_classes: ClassVar[set[AssetClass]]

    @abstractmethod
    def fetch(self, symbol: str, start: date, end: date, interval: str = "1d") -> pd.DataFrame: ...


class AdapterError(RuntimeError):
    """Provider failure (network, parse, rate limit) after retries."""
