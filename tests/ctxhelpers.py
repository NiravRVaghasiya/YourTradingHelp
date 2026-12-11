"""Shared fixtures for the market packs (J-N): a universe of synthetic symbols and context series."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from tests.helpers import make_bars
from yourtradinghelp.features.base import IndicatorContext

STOCKS = ["AAPL", "NVDA", "MSFT", "XLK", "XLF", "XLE", "SMH", "QQQ"]


def series(ts: list[str], values: list[float], avail: list[str] | None = None) -> pd.DataFrame:
    t = pd.to_datetime(ts, utc=True)
    a = pd.to_datetime(avail, utc=True) if avail is not None else t
    return pd.DataFrame({"ts": t, "value": values, "available_from": a})


def stock_universe(
    start: date = date(2018, 1, 2), end: date = date(2022, 12, 30)
) -> dict[str, pd.DataFrame]:
    return {
        s: make_bars(s, start, end, seed=20 + i).set_index("ts", drop=False)
        for i, s in enumerate(STOCKS)
    }


def stock_ctx(symbol: str = "AAPL", **kw: object) -> tuple[pd.DataFrame, IndicatorContext]:
    uni = stock_universe()
    bars = uni.pop(symbol)
    bench = make_bars("SPY", date(2018, 1, 2), date(2022, 12, 30), seed=3).set_index(
        "ts", drop=False
    )
    ctx = IndicatorContext(calendar="xnys", symbol=symbol, universe=uni, benchmark=bench)
    for k, v in kw.items():
        setattr(ctx, k, v)
    return bars, ctx


def shuffle_tail(d: pd.DataFrame, t: int, seed: int) -> pd.DataFrame:
    """Randomise every bar after row t (positions), keeping the index and `close_ts`."""
    rng = np.random.default_rng(seed)
    d = d.copy()
    cols = ["open", "high", "low", "close", "volume"]
    tail = d.iloc[t + 1 :][cols].to_numpy()
    d.iloc[t + 1 :, [d.columns.get_loc(c) for c in cols]] = tail[rng.permutation(len(tail))] * 1.3
    return d
