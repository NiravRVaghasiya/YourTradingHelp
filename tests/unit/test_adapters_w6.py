"""Intraday adapters: Dukascopy, Alpaca, ccxt intraday, Yahoo 4h from 1h (spec 6.1, 6.2.8)."""

from __future__ import annotations

import lzma
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
import pytest

from yourtradinghelp.core import clock
from yourtradinghelp.core.config import DataCfg
from yourtradinghelp.data.alpaca import AlpacaAdapter
from yourtradinghelp.data.base import RAW_COLUMNS, AdapterError, DataAdapter
from yourtradinghelp.data.ccxt_adapter import CcxtAdapter
from yourtradinghelp.data.dukascopy import RECORD, DukascopyAdapter
from yourtradinghelp.data.fetch import fetch_symbol
from yourtradinghelp.data.store import Store
from yourtradinghelp.data.synthetic import SyntheticAdapter

NOW = datetime(2022, 3, 18, 22, 0, tzinfo=UTC)


def bi5(ticks: list[tuple[int, float, float]], scale: float = 100000.0) -> bytes:
    raw = b"".join(
        RECORD.pack(ms, round(a * scale), round(b * scale), 1.0, 1.0) for ms, a, b in ticks
    )
    return lzma.compress(raw)


def test_dukascopy_builds_bars_from_bid_ticks_with_tick_volume() -> None:
    seen: list[str] = []
    blob = bi5(
        [
            (0, 1.1002, 1.1000),
            (30_000, 1.1006, 1.1004),
            (61_000, 1.1001, 1.0999),
            (62_000, 1.1010, 1.1008),
        ]
    )

    def fetcher(url: str) -> bytes:
        seen.append(url)
        return blob if url.endswith("/2022/02/09/10h_ticks.bi5") else b""  # month is zero-based

    a = DukascopyAdapter(fetcher)
    df = a.fetch("EURUSD", date(2022, 3, 9), date(2022, 3, 9), "1m")
    assert list(df.columns) == RAW_COLUMNS
    assert any("EURUSD/2022/02/09/10h" in u for u in seen)
    assert len(df) == 2
    first = df.iloc[0]
    assert first["ts"] == pd.Timestamp("2022-03-09 10:00", tz="UTC")
    assert (
        first["open"],
        first["high"],
        first["low"],
        first["close"],
        first["volume"],
    ) == pytest.approx((1.1000, 1.1004, 1.1000, 1.1004, 2.0))
    assert df.iloc[1]["volume"] == 2.0  # tick count, not traded volume
    assert not any("/2022/02/12/" in u for u in seen)  # no Saturday files


def test_dukascopy_jpy_scale_and_limits() -> None:
    blob = bi5([(0, 130.502, 130.500)], scale=1000.0)
    a = DukascopyAdapter(lambda u: blob if "10h" in u else b"")
    df = a.fetch("USDJPY", date(2022, 3, 9), date(2022, 3, 9), "1h")
    assert df["close"].iloc[0] == pytest.approx(130.5)
    with pytest.raises(AdapterError):
        a.fetch("EURUSD", date(2022, 3, 9), date(2022, 3, 9), "4h")
    with pytest.raises(AdapterError):
        a.fetch("EURUSD", date(2020, 1, 1), date(2022, 3, 9), "1m")


def test_alpaca_pages_and_uses_data_endpoint_only() -> None:
    calls: list[tuple[str, dict[str, str]]] = []
    pages = [
        {
            "bars": [{"t": "2022-03-09T14:30:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100}],
            "next_page_token": "p2",
        },
        {
            "bars": [{"t": "2022-03-09T14:35:00Z", "o": 1.5, "h": 2, "l": 1, "c": 1.8, "v": 50}],
            "next_page_token": None,
        },
    ]

    def get(url: str, headers: dict[str, str]) -> dict[str, Any]:
        calls.append((url, headers))
        return pages[len(calls) - 1]

    a = AlpacaAdapter(get, key_id="k", secret="s")
    df = a.fetch("SPY", date(2022, 3, 9), date(2022, 3, 9), "5m")
    assert len(df) == 2 and df["ts"].iloc[0] == pd.Timestamp("2022-03-09 14:30", tz="UTC")
    assert all(u.startswith("https://data.alpaca.markets/v2/stocks/SPY/bars") for u, _ in calls)
    assert "page_token=p2" in calls[1][0] and "timeframe=5Min" in calls[0][0]
    assert calls[0][1]["APCA-API-KEY-ID"] == "k"
    with pytest.raises(AdapterError, match="ALPACA_KEY_ID"):
        AlpacaAdapter(get, key_id="", secret="").fetch(
            "SPY", date(2022, 3, 9), date(2022, 3, 9), "5m"
        )


class FakeExchange:
    has: ClassVar[dict[str, bool]] = {}

    def fetch_ohlcv(self, sym: str, tf: str, since: int, limit: int) -> list[list[float]]:
        step = 300_000
        t0 = int(datetime(2022, 6, 1, tzinfo=UTC).timestamp() * 1000)
        rows = [[t0 + i * step, 100 + i, 101 + i, 99 + i, 100.5 + i, 10.0] for i in range(300)]
        return [r for r in rows if r[0] >= since][:limit]


def test_ccxt_intraday_bars_flow_through_ingest_with_utc_sessions(tmp_path: Path) -> None:
    from yourtradinghelp.data.ingest import normalize_bars

    raw = CcxtAdapter(FakeExchange()).fetch("BTC-USD", date(2022, 6, 1), date(2022, 6, 1), "5m")
    assert raw["ts"].dt.tz is not None and len(raw) == 288 + 0 or len(raw) > 200
    bars, w = normalize_bars(
        raw, symbol="BTC-USD", timeframe="5m", source="ccxt", calendar="crypto",
        fetched_at=NOW + timedelta(days=100), finality=DataCfg().finality_s,
    )  # fmt: skip
    assert (bars["close_ts"] - bars["ts"] == pd.Timedelta(minutes=5)).all()
    assert bars["ts"].iloc[0] == pd.Timestamp("2022-06-01", tz="UTC")


class OneHourOnly(DataAdapter):
    """A provider with 1h but no 4h bars (like Yahoo): fetch builds the 4h series."""

    name: ClassVar[str] = "synthetic"
    asset_classes: ClassVar[set[Any]] = {"fx"}
    native_intervals: ClassVar[frozenset[str]] = frozenset({"1h"})
    requested: ClassVar[list[tuple[date, str]]] = []

    def fetch(self, symbol: str, start: date, end: date, interval: str = "1d") -> pd.DataFrame:
        OneHourOnly.requested.append((start, interval))
        return SyntheticAdapter(seed=2, calendar_of=lambda _s: "fx").fetch(
            symbol, start, end, interval
        )


def test_4h_is_built_from_1h_anchored_at_17_new_york_and_stored(tmp_path: Path) -> None:
    with Store.open(tmp_path) as st:
        r = fetch_symbol(
            st, OneHourOnly(), "EURUSD", cfg=DataCfg(), calendar="fx", timeframe="4h", now=NOW
        )
        assert r.rows > 0
        b = st.read_bars("EURUSD", "4h")
    assert OneHourOnly.requested[-1][1] == "1h"
    assert {t.astimezone(clock.NY).strftime("%H:%M") for t in b.index} == {
        "17:00",
        "21:00",
        "01:00",
        "05:00",
        "09:00",
        "13:00",
    }
    assert (b["close_ts"] <= NOW).all()  # only closed bars are stored


def test_intraday_history_is_limited_by_config(tmp_path: Path) -> None:
    OneHourOnly.requested.clear()
    with Store.open(tmp_path) as st:
        fetch_symbol(
            st, SyntheticAdapter(calendar_of=lambda _s: "fx"), "EURUSD",
            cfg=DataCfg(history_years=10, intraday_history_days={"5m": 20}), calendar="fx",
            timeframe="5m", now=NOW,
        )  # fmt: skip
        b = st.read_bars("EURUSD", "5m")
    assert b.index[0] >= pd.Timestamp(NOW - timedelta(days=21))
