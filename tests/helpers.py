"""Shared test helpers: synthetic bars through the real ingest path (no network)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd

from yourtradinghelp.core.config import Finality
from yourtradinghelp.data.ingest import normalize_bars
from yourtradinghelp.data.synthetic import SyntheticAdapter

LATE = datetime(2030, 1, 1, tzinfo=UTC)  # fetched long after every bar closed -> all final


def make_trend_bars(
    start: date = date(2014, 1, 2),
    end: date = date(2022, 12, 30),
    *,
    seed: int = 3,
    block: int = 260,
) -> pd.DataFrame:
    """Daily bars with alternating up and down drift blocks (every strategy sees both states)."""
    import numpy as np

    raw = SyntheticAdapter(seed=seed).fetch("SPY", start, end)
    n = len(raw)
    rng = np.random.default_rng(seed)
    drift = np.where((np.arange(n) // block) % 2 == 0, 0.0015, -0.0015)
    ret = drift + rng.normal(0, 0.011, n)
    close = 100 * np.exp(np.cumsum(ret))
    prev = np.concatenate([[100.0], close[:-1]])
    op = prev * np.exp(rng.normal(0, 0.003, n))
    hi = np.maximum(op, close) * np.exp(np.abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(op, close) * np.exp(-np.abs(rng.normal(0, 0.004, n)))
    raw = raw.assign(open=op, high=hi, low=lo, close=close, adj_close=close)
    bars, _ = normalize_bars(
        raw, symbol="SPY", timeframe="1d", source="synthetic", calendar="xnys",
        fetched_at=LATE, finality=Finality(),
    )  # fmt: skip
    return bars


def make_bars(
    symbol: str = "SPY",
    start: date = date(2020, 1, 2),
    end: date = date(2022, 12, 30),
    *,
    seed: int = 7,
    source: str = "synthetic",
    calendar: str = "xnys",
    fetched_at: datetime = LATE,
) -> pd.DataFrame:
    raw = SyntheticAdapter(seed=seed, calendar_of=lambda _s: calendar).fetch(symbol, start, end)
    bars, _ = normalize_bars(
        raw,
        symbol=symbol,
        timeframe="1d",
        source=source,
        calendar=calendar,
        fetched_at=fetched_at,
        finality=Finality(),
    )
    return bars
