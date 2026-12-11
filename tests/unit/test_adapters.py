"""Yahoo and Stooq adapters against recorded-style fixtures; no network."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd
import pytest

from yourtradinghelp.core.config import Finality
from yourtradinghelp.data.base import AdapterError
from yourtradinghelp.data.ingest import normalize_bars
from yourtradinghelp.data.stooq import StooqAdapter, parse_stooq_csv, to_stooq_symbol
from yourtradinghelp.data.yahoo import YahooAdapter, parse_yfinance_frame, to_yahoo_symbol

STOOQ_CSV = """Date,Open,High,Low,Close,Volume
2024-01-02,472.16,473.67,470.49,472.65,123456789
2024-01-03,470.43,471.19,468.17,468.79,98765432
2024-01-04,468.30,470.96,467.05,467.28,87654321
"""


def _yf_frame(tz: str | None = "America/New_York", multi: bool = True) -> pd.DataFrame:
    idx = pd.DatetimeIndex(["2024-01-02", "2024-01-03"], tz=tz)
    cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    df = pd.DataFrame(
        [
            [472.16, 473.67, 470.49, 472.65, 470.1, 1000],
            [470.43, 471.19, 468.17, 468.79, 466.3, 2000],
        ],
        index=idx,
        columns=pd.MultiIndex.from_product([cols, ["SPY"]]) if multi else cols,
    )
    df.index.name = "Date"
    return df


def test_parse_yfinance_daily_multiindex_and_tz() -> None:
    raw = parse_yfinance_frame(_yf_frame(), "1d")
    assert list(raw.columns) == ["ts", "open", "high", "low", "close", "adj_close", "volume"]
    assert raw["ts"].tolist() == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    assert raw["ts"].dt.tz is None
    assert raw["adj_close"].iloc[0] == 470.1
    flat = parse_yfinance_frame(_yf_frame(tz=None, multi=False), "1d")
    pd.testing.assert_frame_equal(raw, flat)


def test_parse_yfinance_intraday_is_utc_aware() -> None:
    idx = pd.DatetimeIndex(["2024-01-02 09:30", "2024-01-02 09:35"], tz="America/New_York")
    df = pd.DataFrame(
        {
            "Open": [1.0, 1.0],
            "High": [2.0, 2.0],
            "Low": [0.5, 0.5],
            "Close": [1.5, 1.5],
            "Volume": [1, 2],
        },
        index=idx,
    )
    raw = parse_yfinance_frame(df, "5m")
    assert str(raw["ts"].dt.tz) == "UTC" and raw["ts"].iloc[0].hour == 14
    assert raw["adj_close"].isna().all()
    with pytest.raises(AdapterError):
        parse_yfinance_frame(df.tz_localize(None), "5m")
    assert parse_yfinance_frame(pd.DataFrame(), "1d").empty


def test_yahoo_retries_with_backoff_then_succeeds() -> None:
    calls: list[str] = []
    sleeps: list[float] = []

    def dl(sym: str, s: date, e: date, i: str) -> pd.DataFrame:
        calls.append(sym)
        if len(calls) < 3:
            raise RuntimeError("429 Too Many Requests")
        return _yf_frame()

    a = YahooAdapter(dl, sleep=sleeps.append)
    out = a.fetch("SPY", date(2024, 1, 2), date(2024, 1, 3))
    assert len(out) == 2 and len(calls) == 3 and sleeps == [1.0, 2.0]


def test_yahoo_gives_up_after_three_attempts() -> None:
    def dl(*_a: object) -> pd.DataFrame:
        raise RuntimeError("down")

    with pytest.raises(AdapterError, match="3 attempts"):
        YahooAdapter(dl, sleep=lambda _s: None).fetch("SPY", date(2024, 1, 2), date(2024, 1, 3))
    with pytest.raises(AdapterError, match="interval"):
        YahooAdapter(dl).fetch("SPY", date(2024, 1, 2), date(2024, 1, 3), "4h")


def test_yahoo_symbol_mapping() -> None:
    assert to_yahoo_symbol("EURUSD") == "EURUSD=X"
    assert to_yahoo_symbol("BTC-USD") == "BTC-USD" and to_yahoo_symbol("SPY") == "SPY"


def test_stooq_parse_and_symbols() -> None:
    raw = parse_stooq_csv(STOOQ_CSV)
    assert len(raw) == 3 and raw["adj_close"].isna().all()
    assert raw["ts"].is_monotonic_increasing
    assert parse_stooq_csv("No data").empty and parse_stooq_csv("").empty
    assert to_stooq_symbol("SPY") == "spy.us" and to_stooq_symbol("^SPX") == "^spx"
    assert to_stooq_symbol("BRK-B") == "brk.b.us"
    with pytest.raises(AdapterError):
        to_stooq_symbol("BTC-USD")
    with pytest.raises(AdapterError, match="bot check"):  # seen live: an HTML page, not "no data"
        parse_stooq_csv("<!DOCTYPE html><html><noscript>verify your browser</noscript></html>")


def test_stooq_fetch_builds_url_and_retries() -> None:
    urls: list[str] = []

    def get(url: str) -> str:
        urls.append(url)
        if len(urls) == 1:
            raise OSError("reset")
        return STOOQ_CSV

    a = StooqAdapter(get, sleep=lambda _s: None)
    out = a.fetch("SPY", date(2024, 1, 2), date(2024, 1, 4))
    assert len(out) == 3 and len(urls) == 2
    assert "s=spy.us" in urls[0] and "d1=20240102" in urls[0] and "d2=20240104" in urls[0]
    with pytest.raises(AdapterError):
        a.fetch("SPY", date(2024, 1, 2), date(2024, 1, 4), "5m")


def test_adapter_output_flows_through_ingest() -> None:
    raw = StooqAdapter(lambda _u: STOOQ_CSV).fetch("SPY", date(2024, 1, 2), date(2024, 1, 4))
    out, warns = normalize_bars(
        raw, symbol="SPY", timeframe="1d", source="stooq", calendar="xnys",
        fetched_at=datetime(2024, 1, 5, 12, tzinfo=UTC), finality=Finality(),
    )  # fmt: skip
    assert len(out) == 3 and out["is_final"].all() and not warns
    assert out["adj_close"].isna().all()
