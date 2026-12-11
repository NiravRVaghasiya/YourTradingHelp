"""Dukascopy adapter (spec 6.1, optional): FX and CFD history down to 1 minute.

Dukascopy publishes one LZMA-compressed tick file per hour, `.../<PAIR>/<YYYY>/<MM-1>/<DD>/<HH>h_ticks.bi5`
(the month is zero-based). Each record is 20 bytes, big-endian: milliseconds since the hour
(uint32), ask and bid (uint32, price x 100000, or x 1000 for JPY pairs), ask and bid volume
(float32). Bars are built from the bid price; `volume` is the **tick count** (tick volume, spec
6.2.6), so volume indicators are labelled "proxy" on FX. Check Dukascopy's terms before use.

Network access goes through an injected `fetcher(url) -> bytes` (empty bytes = no file, e.g. a
weekend hour); the real download was never run from this build, and the file layout above is
written from memory of the public format and covered by a round-trip test only.
"""

from __future__ import annotations

import lzma
import struct
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import ClassVar

import pandas as pd

from yourtradinghelp.core.enums import AssetClass
from yourtradinghelp.data.base import RAW_COLUMNS, AdapterError, DataAdapter

URL = "https://datafeed.dukascopy.com/datafeed/{pair}/{y}/{m:02d}/{d:02d}/{h:02d}h_ticks.bi5"
RECORD = struct.Struct(">IIIff")
FREQ = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h"}
MAX_HOURS = 24 * 400  # refuse a request that would need more than ~400 days of hourly files

Fetcher = Callable[[str], bytes]


def _urlopen_fetcher(url: str) -> bytes:  # pragma: no cover - network
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=30) as r:  # noqa: S310 - fixed https host
            return bytes(r.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return b""
        raise AdapterError(f"dukascopy {url}: HTTP {e.code}") from e
    except OSError as e:
        raise AdapterError(f"dukascopy {url}: {e}") from e


def parse_ticks(blob: bytes, hour: datetime, jpy: bool) -> pd.DataFrame:
    """Decompressed `.bi5` bytes -> `ts` (UTC), `bid` price and `ask` price."""
    if not blob:
        return pd.DataFrame(columns=["ts", "bid", "ask"])
    raw = lzma.decompress(blob)
    if len(raw) % RECORD.size:
        raise AdapterError("dukascopy tick file has a truncated record")
    scale = 1000.0 if jpy else 100000.0
    rows = [RECORD.unpack_from(raw, i) for i in range(0, len(raw), RECORD.size)]
    return pd.DataFrame(
        {
            "ts": [hour + timedelta(milliseconds=r[0]) for r in rows],
            "ask": [r[1] / scale for r in rows],
            "bid": [r[2] / scale for r in rows],
        }
    )


def ticks_to_bars(ticks: pd.DataFrame, interval: str) -> pd.DataFrame:
    if ticks.empty:
        return pd.DataFrame(columns=RAW_COLUMNS)
    t = ticks.set_index(pd.DatetimeIndex(pd.to_datetime(ticks["ts"], utc=True)))
    g = t["bid"].resample(FREQ[interval], label="left", closed="left")
    bars = pd.DataFrame(
        {
            "open": g.first(),
            "high": g.max(),
            "low": g.min(),
            "close": g.last(),
            "volume": g.count().astype(float),
        }
    ).dropna(subset=["open"])
    bars["adj_close"] = float("nan")
    bars.insert(0, "ts", bars.index)
    return bars.reset_index(drop=True)[RAW_COLUMNS]


class DukascopyAdapter(DataAdapter):
    name: ClassVar[str] = "dukascopy"
    asset_classes: ClassVar[set[AssetClass]] = {"fx", "commodity"}
    native_intervals: ClassVar[frozenset[str]] = frozenset(FREQ)  # 4h is built from 1h

    def __init__(self, fetcher: Fetcher | None = None) -> None:
        self._fetch = fetcher or _urlopen_fetcher

    def fetch(self, symbol: str, start: date, end: date, interval: str = "1d") -> pd.DataFrame:
        if interval not in FREQ:
            raise AdapterError(f"dukascopy serves {sorted(FREQ)} bars, not {interval!r}")
        pair = symbol.upper().replace("/", "")
        t0 = datetime(start.year, start.month, start.day, tzinfo=UTC)
        t1 = datetime(end.year, end.month, end.day, tzinfo=UTC) + timedelta(days=1)
        hours = int((t1 - t0).total_seconds() // 3600)
        if hours > MAX_HOURS:
            raise AdapterError(f"dukascopy: {hours} hourly files requested; narrow the range")
        frames = []
        h = t0
        while h < t1:
            if h.weekday() != 5:  # no files on Saturday
                url = URL.format(pair=pair, y=h.year, m=h.month - 1, d=h.day, h=h.hour)
                frames.append(parse_ticks(self._fetch(url), h, pair.endswith("JPY")))
            h += timedelta(hours=1)
        ticks = (
            pd.concat([f for f in frames if not f.empty], ignore_index=True)
            if any(not f.empty for f in frames)
            else pd.DataFrame(columns=["ts", "bid", "ask"])
        )
        return ticks_to_bars(ticks, interval)
