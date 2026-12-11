"""Incremental fetch (spec 6.1 Store).

* Download only from `max(ts) - 5 days` to cover provider revisions.
* When the adjustment factor (`adj_close / close`) of any overlapping stored bar changes
  (split or dividend), refetch the full series and replace it. The FeatureStore keeps no
  cross-run cache in Week 1, so there is nothing else to invalidate.
* Primary source first; on `AdapterError` the whole series comes from the fallback.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Literal

import numpy as np
import pandas as pd

from yourtradinghelp.core.config import DataCfg
from yourtradinghelp.data.base import AdapterError, DataAdapter
from yourtradinghelp.data.ingest import finality_seconds, normalize_bars
from yourtradinghelp.data.resample import resample_bars
from yourtradinghelp.data.store import Store

log = logging.getLogger(__name__)
_BASE_FOR = {"4h": "1h"}  # bars a provider lacks are built from this base timeframe
REVISION_DAYS = 5
FACTOR_TOL = 1e-6


@dataclass
class FetchResult:
    symbol: str
    source: str
    rows: int = 0
    full_refetch: bool = False
    warnings: list[str] = field(default_factory=list)


def _factor(df: pd.DataFrame) -> pd.Series:
    return (df["adj_close"] / df["close"]).where(df["adj_close"].notna())


def adjustment_changed(stored: pd.DataFrame, new: pd.DataFrame) -> bool:
    """True when any bar present in both has a different adj_close/close factor."""
    if stored.empty or new.empty:
        return False
    a = stored.set_index("ts")
    b = new.set_index("ts")
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return False
    fa, fb = _factor(a.loc[common]), _factor(b.loc[common])
    both = fa.notna() & fb.notna()
    if not both.any():
        return False
    return bool((np.abs(fa[both] - fb[both]) > FACTOR_TOL * np.abs(fa[both])).any())


def fetch_symbol(
    store: Store,
    adapter: DataAdapter,
    symbol: str,
    *,
    cfg: DataCfg,
    calendar: str,
    timeframe: str = "1d",
    now: datetime | None = None,
    on_invalid: Literal["raise", "drop"] = "raise",
) -> FetchResult:
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        raise ValueError("naive now")
    res = FetchResult(symbol=symbol, source=adapter.name)
    days = int(365.25 * cfg.history_years)
    if timeframe != "1d":  # intraday history is short: the provider limits come from config
        days = min(days, cfg.intraday_history_days.get(timeframe, days))
    history_start = (now - timedelta(days=days)).date()
    last = store.max_ts(symbol, timeframe, adapter.name)
    start: date = (
        history_start
        if last is None
        else max(history_start, (last - timedelta(days=REVISION_DAYS)).date())
    )
    end = now.date()

    native = getattr(adapter, "native_intervals", None)
    resample_from = None if not native or timeframe in native else _BASE_FOR.get(timeframe)
    if native and timeframe not in native and resample_from is None:
        raise AdapterError(f"{adapter.name} cannot serve {timeframe} bars")

    def _get(s: date) -> tuple[pd.DataFrame, list[str]]:
        if resample_from is not None:  # e.g. Yahoo has no 4h: build it from 1h, session-anchored
            raw1 = adapter.fetch(symbol, s, end, resample_from)
            base, w = normalize_bars(
                raw1, symbol=symbol, timeframe=resample_from, source=adapter.name,
                calendar=calendar, fetched_at=now, finality=cfg.finality_s, on_invalid=on_invalid,
            )  # fmt: skip
            hi = resample_bars(
                base.set_index("ts", drop=False), calendar, timeframe, base_tf=resample_from
            )
            hi = hi.reset_index(drop=True)
            hi["is_final"] = hi["fetched_at"] >= hi["close_ts"] + timedelta(
                seconds=finality_seconds(timeframe, cfg.finality_s)
            )
            return hi[list(base.columns)], w
        raw = adapter.fetch(symbol, s, end, timeframe)
        return normalize_bars(
            raw,
            symbol=symbol,
            timeframe=timeframe,
            source=adapter.name,
            calendar=calendar,
            fetched_at=now,
            finality=cfg.finality_s,
            on_invalid=on_invalid,
        )

    bars, warns = _get(start)
    res.warnings += warns
    if last is not None and not bars.empty:
        stored = store.read_bars(
            symbol, timeframe, start=bars["ts"].min().to_pydatetime(), source=adapter.name
        ).reset_index()
        if adjustment_changed(
            stored[["ts", "close", "adj_close"]], bars[["ts", "close", "adj_close"]]
        ):
            log.info("%s: adjustment factor changed, refetching full series", symbol)
            bars, warns = _get(history_start)
            res.warnings += warns
            res.full_refetch = True
    if res.full_refetch:
        res.rows = store.replace_series(bars, symbol, timeframe, adapter.name)
    else:
        res.rows = store.upsert_bars(bars)
    return res


def fetch_with_fallback(
    store: Store,
    adapters: list[DataAdapter],
    symbol: str,
    **kw: object,
) -> FetchResult:
    """Try adapters in order (primary, then fallback); the series is never mixed."""
    last_err: Exception | None = None
    for a in adapters:
        try:
            return fetch_symbol(store, a, symbol, **kw)  # type: ignore[arg-type]
        except AdapterError as e:
            log.warning("%s: %s failed (%s); trying next source", symbol, a.name, e)
            last_err = e
    raise AdapterError(f"{symbol}: all sources failed: {last_err}")
