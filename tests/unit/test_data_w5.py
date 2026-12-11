"""Week 5 data: market context, ccxt adapter, XTB import (all offline, on fixtures)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from tests.helpers import make_trend_bars
from yourtradinghelp.agents import templates
from yourtradinghelp.agents.context import macro_inputs
from yourtradinghelp.data.base import AdapterError, DataAdapter
from yourtradinghelp.data.ccxt_adapter import CcxtAdapter, to_ccxt_symbol
from yourtradinghelp.data.context import fetch_fred, fetch_vix, market_snapshot, parse_fred
from yourtradinghelp.data.store import Store
from yourtradinghelp.data.xtb_csv import XtbImportError, import_trades, parse_xtb_csv, read_trades

NOW = datetime(2022, 6, 1, 12, tzinfo=UTC)


class FakeYahoo(DataAdapter):
    name = "fake"
    asset_classes = {"equity"}

    def fetch(self, symbol: str, start: date, end: date, interval: str = "1d") -> pd.DataFrame:
        if symbol == "^VIX3M" and getattr(self, "fail3m", False):
            raise AdapterError("no data")
        v = {"^VIX": [20.0, 24.0], "^VIX3M": [22.0, 21.0]}[symbol]
        return pd.DataFrame({"ts": pd.to_datetime(["2022-05-30", "2022-05-31"]), "close": v})


@pytest.fixture()
def store(tmp_path: Path):  # type: ignore[no-untyped-def]
    with Store.open(tmp_path / "d") as st:
        yield st


def test_vix_is_visible_only_after_it_is_published(store: Store) -> None:
    # fetched on 1 May for the test: `available_from` is the later of next midnight and the fetch
    fetched = datetime(2022, 5, 1, tzinfo=UTC)
    assert fetch_vix(store, FakeYahoo(), date(2022, 5, 1), date(2022, 6, 1), now=fetched) == {
        "VIX": 2,
        "VIX3M": 2,
    }
    early = market_snapshot(store, datetime(2022, 5, 31, 12, tzinfo=UTC))  # 31 May close not out
    assert early["values"]["vix"] == 20.0
    late = market_snapshot(store, NOW)
    assert late["values"] == {"vix": 24.0, "vix3m": 21.0, "vix_ratio": 1.14}
    assert (
        "VIX" not in late["missing"]
        and "T10Y2Y" in late["missing"]
        and "breadth" in late["missing"]
    )


def test_one_vix_series_failing_is_not_fatal(store: Store) -> None:
    a = FakeYahoo()
    a.fail3m = True  # type: ignore[attr-defined]
    assert fetch_vix(store, a, date(2022, 5, 1), date(2022, 6, 1), now=NOW)["VIX3M"] == 0
    assert "vix3m" not in market_snapshot(store, NOW)["values"]


FRED = json.dumps(
    {
        "observations": [
            {"date": "2022-05-30", "value": "0.25"},
            {"date": "2022-05-31", "value": "."},
        ]
    }
)


def test_fred_parse_lag_and_missing_key(store: Store) -> None:
    df = parse_fred(FRED, lag_days=1, fetched_at=datetime(2022, 5, 1, tzinfo=UTC))
    assert len(df) == 1 and df["available_from"].iloc[0] == pd.Timestamp("2022-05-31")
    assert fetch_fred(store, ["T10Y2Y"], None, date(2022, 1, 1), http_get=lambda u: FRED) == {}
    urls: list[str] = []
    done = fetch_fred(
        store, ["T10Y2Y"], "KEY", date(2022, 1, 1), now=NOW,
        http_get=lambda u: urls.append(u) or FRED,  # type: ignore[func-returns-value]
    )  # fmt: skip
    assert done == {"T10Y2Y": 1} and "series_id=T10Y2Y" in urls[0]
    assert market_snapshot(store, NOW)["values"]["t10y2y"] == 0.25


def test_fred_failure_does_not_leak_the_key(store: Store, caplog: pytest.LogCaptureFixture) -> None:
    def boom(url: str) -> str:
        raise OSError(url)

    assert fetch_fred(store, ["DTB3"], "SECRETKEY", date(2022, 1, 1), http_get=boom) == {"DTB3": 0}
    assert "SECRETKEY" not in caplog.text


def test_breadth_counts_symbols_above_sma200(store: Store) -> None:
    from yourtradinghelp.data.fetch import fetch_symbol  # noqa: F401  (bars come from the helper below)

    bars = make_trend_bars(end=date(2018, 12, 31))
    for sym, factor in (("AAA", 1.0), ("BBB", 1.0)):
        b = bars.assign(symbol=sym, close=bars["close"] * factor)
        store.upsert_bars(b)
    from yourtradinghelp.data.context import breadth

    r = breadth(store, ["AAA", "BBB", "NONE"], datetime(2030, 1, 1, tzinfo=UTC))
    assert r is not None and r["symbols"] == 2.0 and r["pct_above_sma200"] in (0.0, 100.0)
    assert breadth(store, ["AAA"], datetime(2030, 1, 1, tzinfo=UTC)) is None  # needs 2 symbols


def test_macro_inputs_use_market_values_and_template_quotes_only_them() -> None:
    bars = make_trend_bars(end=date(2018, 12, 31)).set_index("ts", drop=False)
    market = {
        "values": {"vix": 24.0, "vix3m": 21.0, "vix_ratio": 1.14, "t10y2y": 0.25},
        "missing": ["credit spread", "breadth"],
    }
    m = macro_inputs(bars, "HIGH_VOL", {"trend": 0.5}, market)
    assert m["inputs"]["vix"] == 24.0 and "vix_ratio" in m["stress"]
    assert m["not_available"] == ["credit spread", "breadth"]
    text = templates.macro({"macro": m}, [])["backdrop"]
    assert "VIX is 24.0" in text and "above one" in text and "0.25" in text
    assert "VIX" in macro_inputs(bars, "HIGH_VOL", {})["not_available"]  # no market data: as before


class FakeExchange:
    def __init__(self) -> None:
        self.calls = 0
        self.has = {"fetchFundingRateHistory": True}

    def fetch_ohlcv(self, sym: str, tf: str, since: int, limit: int) -> list[list[float]]:
        self.calls += 1
        day = 86_400_000
        t0 = int(datetime(2022, 1, 1, tzinfo=UTC).timestamp() * 1000)
        rows = [[t0 + i * day, 10 + i, 12 + i, 9 + i, 11 + i, 5.0] for i in range(10)]
        return [r for r in rows if r[0] >= since][:4]  # pages of 4 to exercise paging

    def fetch_funding_rate_history(
        self, sym: str, since: object, limit: int
    ) -> list[dict[str, float]]:
        return [{"timestamp": 1_640_995_200_000, "fundingRate": 0.0001}]


def test_ccxt_pages_dedupes_and_labels_daily_bars_by_date() -> None:
    ex = FakeExchange()
    df = CcxtAdapter(exchange=ex).fetch("BTC-USD", date(2022, 1, 1), date(2022, 1, 10))
    assert len(df) == 10 and ex.calls >= 3
    assert df["ts"].iloc[0] == pd.Timestamp("2022-01-01") and df["ts"].is_monotonic_increasing
    assert list(df.columns) == ["ts", "open", "high", "low", "close", "adj_close", "volume"]
    assert len(CcxtAdapter(exchange=ex).fetch("BTC-USD", date(2022, 1, 1), date(2022, 1, 3))) == 3
    assert CcxtAdapter(exchange=ex).fetch_funding_rates("BTC-USD")["rate"].iloc[0] == 0.0001


def test_ccxt_symbols_and_errors() -> None:
    assert to_ccxt_symbol("BTC-USD") == "BTC/USDT" and to_ccxt_symbol("ETH/BTC") == "ETH/BTC"
    with pytest.raises(AdapterError):
        to_ccxt_symbol("BTC")

    class Down:
        def fetch_ohlcv(self, *a: object) -> list[list[float]]:
            raise TimeoutError("down")

    with pytest.raises(AdapterError, match="TimeoutError"):
        CcxtAdapter(exchange=Down()).fetch("BTC-USD", date(2022, 1, 1), date(2022, 1, 2))
    with pytest.raises(AdapterError):
        CcxtAdapter(exchange=FakeExchange()).fetch(
            "BTC-USD", date(2022, 1, 1), date(2022, 1, 2), "3m"
        )


XTB = (
    "Position;Symbol;Type;Volume;Open time;Open price;Close time;Close price;Commission;Profit\n"
    "1;US500;BUY;0,5;02.03.2022 10:15:00;4300,5;04.03.2022 16:00:00;4350,25;-1,2;24,9\n"
    "2;EURUSD;SELL;1;07.03.2022 08:00:00;1.0950;;;0;\n"
    "3;;Deposit;;;;;;;100\n"
)


def test_xtb_parse_import_dedupe_and_read(store: Store) -> None:
    df = parse_xtb_csv(XTB, symbol_map={"US500": "SPY"})
    assert list(df["symbol"]) == [
        "SPY",
        "SPY",
        "EURUSD",
    ]  # deposit skipped, open row only for the open trade
    assert list(df["side"]) == ["BUY", "SELL", "SELL"]
    assert df["qty"].iloc[0] == 0.5 and df["price"].iloc[0] == 4300.5 and df["fees"].iloc[0] == 1.2
    assert df["ts"].iloc[0] == pd.Timestamp("2022-03-02 10:15:00")
    assert import_trades(store, df) == 3 and import_trades(store, df) == 0  # same file twice
    spy = read_trades(store, "SPY")
    assert [t["side"] for t in spy] == ["BUY", "SELL"] and spy[0]["ts"] == "2022-03-02T10:15:00Z"


def test_xtb_column_map_and_clear_error() -> None:
    csv_text = "sym,dir,lots,t,px\nSPY,BUY,1,2022-03-02 10:00:00,400\n"
    cm = {"symbol": "sym", "side": "dir", "qty": "lots", "open_time": "t", "open_price": "px"}
    assert len(parse_xtb_csv(csv_text, cm)) == 1
    with pytest.raises(XtbImportError, match="column_map"):
        parse_xtb_csv(csv_text)
    assert parse_xtb_csv("").empty
