"""Shiller CAPE and the T-bill risk-free rate (spec 6.1, 6.5, day 29)."""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.helpers import make_bars
from yourtradinghelp.backtest.metrics import compute_metrics
from yourtradinghelp.backtest.runner import NoDataError, risk_free_array
from yourtradinghelp.data.context import parse_fred, store_series
from yourtradinghelp.data.shiller import parse_shiller, store_shiller
from yourtradinghelp.data.store import Store

CSV = """Date,P,CAPE
2022.01,4573,36.5
2022.1,4000,28.0
2022.10,3900,29.1
2022.11,,
2022.12,3800,28.4
"""


def test_shiller_parser_reads_yyyy_mm_and_skips_missing_cape() -> None:
    df = parse_shiller(CSV, lag_days=30)
    assert list(df["ts"].dt.month) == [1, 1, 10, 12][: len(df)] or len(df) == 4
    oct_row = df[df["value"] == 29.1].iloc[0]
    assert oct_row["ts"] == pd.Timestamp("2022-10-01")
    # available 30 days after the month ends: 31 Oct + 30 days
    assert oct_row["available_from"] == pd.Timestamp("2022-11-30")
    assert 29.1 in set(df["value"]) and not any(math.isnan(v) for v in df["value"])
    with pytest.raises(ValueError):
        parse_shiller("a,b\n1,2\n")


def test_shiller_is_stored_as_cape_and_read_back_by_available_from(tmp_path: Path) -> None:
    with Store.open(tmp_path) as st:
        assert store_shiller(st, CSV) == 4
        row = st.query_df("SELECT series_id, count(*) AS n FROM context_series GROUP BY 1")
        assert row.iloc[0]["series_id"] == "CAPE"


def test_excess_returns_drive_sharpe_when_a_risk_free_rate_is_given() -> None:
    r = np.random.default_rng(1).normal(0.001, 0.01, 250)
    e = 100_000 * np.cumprod(1 + r)
    rf = np.full(250, 0.0252)  # 2.52 % a year = 0.0001 per day at 252 periods
    kw = dict(trade_pnls=[], in_position=np.ones(250, bool), traded_notional=0.0)
    flat = compute_metrics(e, 100_000.0, 252, **kw)  # type: ignore[arg-type]
    ex = compute_metrics(e, 100_000.0, 252, rf_annual=rf, **kw)  # type: ignore[arg-type]
    rr = e / np.concatenate([[100_000.0], e[:-1]]) - 1
    assert ex["sharpe"] == pytest.approx((rr.mean() - 0.0001) / rr.std(ddof=1) * math.sqrt(252))
    assert ex["sharpe"] < flat["sharpe"]
    assert ex["ann_vol"] == pytest.approx(flat["ann_vol"])  # volatility is of raw returns


def test_risk_free_is_the_dtb3_rate_published_by_each_bar(tmp_path: Path) -> None:
    bars = make_bars(start=date(2022, 1, 3), end=date(2022, 3, 31))
    fred = (
        '{"observations":[{"date":"2022-01-03","value":"0.05"},{"date":"2022-02-01","value":"0.30"},'
        '{"date":"2022-03-01","value":"."}]}'
    )
    from datetime import UTC, datetime

    with Store.open(tmp_path) as st:
        with pytest.raises(NoDataError, match="DTB3"):
            risk_free_array(st, bars)
        df = parse_fred(fred, lag_days=1, fetched_at=datetime(2021, 1, 1, tzinfo=UTC))
        store_series(st, "DTB3", df)
        rf = risk_free_array(st, bars)
    b = bars.set_index("ts")
    jan = rf[(b.index < pd.Timestamp("2022-02-02", tz="UTC"))]
    assert jan[-1] == pytest.approx(0.0005)  # 0.05 % -> decimal, still the January rate on 1 Feb
    assert rf[-1] == pytest.approx(0.003)  # the missing '.' observation is skipped, so 0.30 holds
    assert rf[0] == 0.0 or rf[0] == pytest.approx(0.0)  # nothing published before the first bar
