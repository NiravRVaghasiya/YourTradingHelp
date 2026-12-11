"""Seeded synthetic bars: geometric Brownian motion with regime switches (spec 6.1).

Offline, deterministic, no vendor data. Daily series are generated from a fixed epoch so that
extending `end` or moving `start` never changes an existing bar. Intraday series are anchored
at `start` (shortcut: generating from the epoch at 1-minute resolution would be millions of
rows; upgrade if intraday reproducibility across start dates is needed).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from datetime import date
from typing import ClassVar

import numpy as np
import pandas as pd

from yourtradinghelp.core import clock
from yourtradinghelp.core.enums import AssetClass
from yourtradinghelp.data.base import RAW_COLUMNS, DataAdapter

EPOCH = date(2000, 1, 3)
DAILY_END = date(2032, 12, 31)  # last date the XNYS calendar is loaded for (core/clock.py)

# (daily drift, daily volatility) of the bull, bear and range regimes
_REGIMES = np.array([[0.0011, 0.008], [-0.0007, 0.020], [0.0002, 0.011]])
_STAY = 0.985


def default_calendar(symbol: str) -> str:
    return "crypto" if symbol.upper().endswith("-USD") else "xnys"


def _seed(symbol: str, seed: int) -> int:
    h = hashlib.sha256(f"{symbol}|{seed}".encode()).digest()
    return int.from_bytes(h[:8], "big")


class SyntheticAdapter(DataAdapter):
    name: ClassVar[str] = "synthetic"
    asset_classes: ClassVar[set[AssetClass]] = {"equity", "etf_index", "fx", "crypto", "commodity"}

    def __init__(self, seed: int = 7, calendar_of: Callable[[str], str] = default_calendar) -> None:
        self.seed = seed
        self.calendar_of = calendar_of

    def fetch(self, symbol: str, start: date, end: date, interval: str = "1d") -> pd.DataFrame:
        cal = self.calendar_of(symbol)
        # Daily: one fixed grid (epoch .. DAILY_END) so the draws never depend on start or end.
        anchor, last = (EPOCH, DAILY_END) if interval == "1d" else (start, end)
        grid = (
            clock.daily_grid(cal, anchor, last)
            if interval == "1d"
            else clock.bar_grid(cal, anchor, last, interval)
        )
        n = len(grid)
        if n == 0:
            return pd.DataFrame(columns=RAW_COLUMNS)
        rng = np.random.default_rng(_seed(symbol, self.seed))
        # regime path (Markov chain, sticky)
        regime = np.empty(n, dtype=int)
        regime[0] = 0
        u = rng.random(n)
        pick = rng.integers(0, 3, n)
        for i in range(1, n):
            regime[i] = regime[i - 1] if u[i] < _STAY else pick[i]
        step = 1.0 if interval == "1d" else math.sqrt(clock.TF_SECONDS[interval] / 86400.0)
        mu = _REGIMES[regime, 0] * step * step  # drift scales with time, vol with its sqrt
        sig = _REGIMES[regime, 1] * step
        z = rng.standard_normal(n)
        ret = mu + sig * z
        gap = 0.25 * sig * rng.standard_normal(n)
        wick_hi = np.abs(rng.standard_normal(n)) * 0.5 * sig
        wick_lo = np.abs(rng.standard_normal(n)) * 0.5 * sig
        p0 = 50.0 + (_seed(symbol, self.seed) % 35000) / 100.0
        close = p0 * np.exp(np.cumsum(ret))
        prev = np.concatenate([[p0], close[:-1]])
        open_ = prev * np.exp(gap)
        high = np.maximum(open_, close) * np.exp(wick_hi)
        low = np.minimum(open_, close) * np.exp(-wick_lo)
        volume = np.round(1e6 * np.exp(0.3 * rng.standard_normal(n)) * (1 + 3 * sig / 0.02))
        ts = grid["ts"]
        if interval == "1d":
            # raw daily bars are labelled by session date, not by instant
            ts = pd.to_datetime(grid["session_date"])
        df = pd.DataFrame(
            {
                "ts": ts,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "adj_close": close,
                "volume": volume,
            }
        )
        if interval == "1d":
            df = df[(df["ts"] >= pd.Timestamp(start)) & (df["ts"] <= pd.Timestamp(end))]
        return df.reset_index(drop=True)
