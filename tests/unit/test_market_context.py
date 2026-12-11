"""Parsers and storage for the market packs (day 31-33). Fixtures follow the documented formats;
no live feed was called, so these tests prove the parsing and visibility rules only."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from tests.helpers import make_bars
from yourtradinghelp.core.config import load_config
from yourtradinghelp.data import market_context as mc
from yourtradinghelp.data.indicator_context import build_context, load_series
from yourtradinghelp.data.store import Store
from yourtradinghelp.profiles.loader import load_profiles

EDGAR = json.dumps(
    {
        "filings": {
            "recent": {
                "form": ["8-K", "10-Q", "8-K", "4"],
                "items": ["2.02,9.01", "", "5.02", ""],
                "acceptanceDateTime": [
                    "2022-02-01T21:05:12.000Z", "2022-02-03T21:00:00.000Z",
                    "2022-03-01T13:00:00.000Z", "2022-02-04T22:00:00.000Z",
                ],
            }
        }
    }
)  # fmt: skip
FORM4 = """<ownershipDocument><nonDerivativeTable>
<nonDerivativeTransaction><transactionAmounts><transactionShares><value>1000</value></transactionShares>
<transactionPricePerShare><value>12.5</value></transactionPricePerShare></transactionAmounts>
<transactionCoding><transactionCode>P</transactionCode></transactionCoding></nonDerivativeTransaction>
<nonDerivativeTransaction><transactionAmounts><transactionShares><value>500</value></transactionShares>
<transactionPricePerShare><value>13</value></transactionPricePerShare></transactionAmounts>
<transactionCoding><transactionCode>S</transactionCode></transactionCoding></nonDerivativeTransaction>
</nonDerivativeTable></ownershipDocument>"""
FINRA = (
    "settlementDate|symbolCode|currentShortPositionQuantity|averageDailyVolumeQuantity|daysToCoverQuantity\n"
    "2022-01-14|AAPL|1000000|500000|2.0\n2022-01-31|AAPL|1200000|500000|2.4\n2022-01-14|NVDA|10|5|1.0\n"
)
COT = (
    "Market and Exchange Names,As of Date in Form YYYY-MM-DD,Commercial Positions-Long (All),"
    "Commercial Positions-Short (All),Noncommercial Positions-Long (All),Noncommercial Positions-Short (All)\n"
    "EURO FX - CHICAGO MERCANTILE EXCHANGE,2022-01-04,100,40,70,90\n"
    "JAPANESE YEN - CHICAGO MERCANTILE EXCHANGE,2022-01-04,10,30,50,20\n"
    "COCOA - ICE,2022-01-04,1,2,3,4\n"
)
EIA = json.dumps({"response": {"data": [{"period": "2022-01-07", "value": "413000"}]}})


def test_edgar_only_item_202_8k_counts_as_earnings() -> None:
    rows = mc.parse_edgar_earnings(EDGAR)
    assert [r["ts"] for r in rows] == [pd.Timestamp("2022-02-01T21:05:12")]
    assert rows[0]["available_from"] == rows[0]["ts"]


def test_form4_keeps_open_market_purchases_only() -> None:
    rows = mc.parse_form4_purchases(FORM4, "2022-02-04T22:00:00Z")
    assert len(rows) == 1 and rows[0]["value"] == 12_500.0


def test_finra_short_interest_is_published_eight_days_after_settlement() -> None:
    out = mc.parse_finra_short_interest(FINRA)
    a = out["AAPL"]
    assert list(a["si"]) == [1_000_000.0, 1_200_000.0] and list(a["dtc"]) == [2.0, 2.4]
    assert a["available_from"].iloc[0] == pd.Timestamp("2022-01-22")
    with pytest.raises(ValueError):
        mc.parse_finra_short_interest("a|b\n1|2\n")


def test_cot_nets_flip_for_usd_base_pairs_and_unknown_markets_are_ignored() -> None:
    out = mc.parse_cot(COT)
    assert set(out) == {"EURUSD", "USDJPY"}
    comm, nonc = out["EURUSD"]
    assert comm["value"].iloc[0] == 60.0 and nonc["value"].iloc[0] == -20.0
    assert out["USDJPY"][0]["value"].iloc[0] == 20.0  # yen futures net short -> USDJPY long
    # as-of Tuesday 4 Jan, released Friday: usable from Saturday 8 Jan, the next trading day after
    assert comm["available_from"].iloc[0] == pd.Timestamp("2022-01-08")
    with pytest.raises(ValueError, match="lacks columns"):
        mc.parse_cot("a,b\n1,2\n")


def test_eia_week_is_available_five_days_after_the_week_ends() -> None:
    f = mc.parse_eia(EIA)
    assert f["value"].iloc[0] == 413000.0 and f["available_from"].iloc[0] == pd.Timestamp(
        "2022-01-12"
    )


def test_ccxt_rows_become_a_frame() -> None:
    f = mc.parse_ccxt_rows(
        [{"timestamp": 1_640_995_200_000, "fundingRate": 0.0001}], "fundingRate", lag_s=0
    )
    assert f["value"].iloc[0] == 0.0001 and f["ts"].iloc[0] == pd.Timestamp("2022-01-01")


def test_import_round_trip_through_the_store(tmp_path: Path) -> None:
    with Store.open(tmp_path) as st:
        assert mc.import_market_file(st, "earnings", EDGAR, "AAPL") == 1
        assert mc.import_market_file(st, "form4", FORM4, "AAPL", "2022-02-04T22:00:00Z") == 1
        assert mc.import_market_file(st, "short-interest", FINRA) == 6
        assert mc.import_market_file(st, "cot", COT) == 4
        assert mc.import_market_file(st, "eia", EIA) == 1
        rows = json.dumps([{"timestamp": 1_640_995_200_000, "fundingRate": 0.0001}])
        assert mc.import_market_file(st, "funding", rows, "BTC-USD") == 1
        with pytest.raises(ValueError, match="needs --symbol"):
            mc.import_market_file(st, "earnings", EDGAR)
        with pytest.raises(ValueError, match="unknown"):
            mc.import_market_file(st, "nope", "x", "AAPL")
        ctx = load_series(st, "AAPL")
        assert {"EVENT:earnings", "EVENT:insider_buy", "SI", "DTC", "EIA_CRUDE"} <= set(ctx)
        assert "COT_COMM" not in ctx  # EURUSD's, not AAPL's
        assert set(load_series(st, "EURUSD")) >= {"COT_COMM", "COT_NONCOMM"}
        assert set(load_series(st, "BTC-USD")) >= {"FUNDING"}
        assert ctx["EVENT:insider_buy"]["value"].iloc[0] == 12_500.0


def test_fetch_rates_stores_each_currency_and_survives_a_failure(tmp_path: Path) -> None:
    def get(url: str) -> str:
        if "IR3TIB01GBM156N" in url:
            raise OSError("down")
        return '{"observations":[{"date":"2022-01-01","value":"1.5"}]}'

    with Store.open(tmp_path) as st:
        assert mc.fetch_rates(st, None, date(2020, 1, 1)) == {}
        got = mc.fetch_rates(
            st, "k", date(2020, 1, 1), http_get=get, now=datetime(2022, 1, 5, tzinfo=UTC)
        )
        assert got["GBP"] == 0 and got["EUR"] == 1 and got["USD"] == 1
        assert {"RATE:EUR", "RATE:USD"} <= set(load_series(st, "EURUSD"))


def test_build_context_reads_watchlist_benchmark_and_series(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    cfg = load_config(root / "config" / "yourtradinghelp.yaml")
    profile = load_profiles(root / "config" / "profiles.yaml")["swing_equity"]
    bars = make_bars("NVDA", date(2021, 1, 4), date(2021, 12, 30))
    with Store.open(tmp_path) as st:
        for sym in ("SPY", "AAPL", "NVDA"):
            st.upsert_bars(make_bars(sym, date(2021, 1, 4), date(2021, 12, 30), seed=len(sym)))
        mc.import_market_file(st, "earnings", EDGAR, "NVDA")
        ctx = build_context(st, cfg, profile, "NVDA", bars)
    assert ctx.symbol == "NVDA" and ctx.calendar == "xnys"
    assert "AAPL" in ctx.universe and "NVDA" not in ctx.universe
    assert ctx.benchmark is not None and len(ctx.benchmark) == len(bars)
    assert "EVENT:earnings" in ctx.context
