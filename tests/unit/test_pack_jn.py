"""Packs J (stocks) and N (breadth) on synthetic bars and fixture context (spec 6.2.7, 11.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.ctxhelpers import series, shuffle_tail, stock_ctx
from yourtradinghelp.features.base import IndicatorContext
from yourtradinghelp.features.registry import get_indicator, list_indicators

SET = settings(max_examples=5, deadline=None, suppress_health_check=[HealthCheck.too_slow])
BARS, CTX = stock_ctx("AAPL")
DAYS = BARS["close_ts"].dt.strftime("%Y-%m-%d")


def _day(i: int) -> str:
    return str(BARS.index[i].date())


# context series used by every J indicator: earnings (one future date known early), Form 4, short
# interest, float, VIX family and put/call
CTX.context = {
    "EVENT:earnings": series(
        [f"{_day(300)}T21:05:00Z", f"{_day(560)}T11:00:00Z", f"{_day(900)}T21:05:00Z"],
        [1.0, 1.0, 1.0],
        [f"{_day(300)}T21:05:00Z", f"{_day(300)}T21:05:00Z", f"{_day(560)}T00:00:00Z"],
    ),
    "EVENT:insider_buy": series(
        [f"{_day(400)}T20:00:00Z", f"{_day(410)}T20:00:00Z", f"{_day(700)}T20:00:00Z"],
        [1e5, 2e5, 5e4],
    ),
    "SI": series([_day(100), _day(200)], [1e6, 2e6], [_day(108), _day(208)]),
    "DTC": series([_day(100), _day(200)], [2.0, 4.0], [_day(108), _day(208)]),
    "FLOAT": series([_day(1)], [5e7]),
    "VIX9D": series([_day(1)], [12.0]),
    "VIX": series([_day(1)], [14.0]),
    "VIX3M": series([_day(1)], [16.0]),
    "VIX6M": series([_day(1)], [18.0]),
    "PUTCALL": series([_day(i) for i in range(1, 40)], [0.8 + 0.01 * i for i in range(1, 40)]),
}
PACKS = [c for p in ("equity", "breadth") for c in list_indicators(pack=p)]
FULL = {c.id: c().run(BARS, CTX) for c in PACKS}


def test_both_packs_are_built() -> None:
    ids = {c.id for c in PACKS}
    assert {
        "rs_sector",
        "earnings_effect",
        "short_interest",
        "insider_buying",
        "float_turnover",
    } <= ids
    assert {
        "mcclellan", "trin", "new_highs_lows", "pct_above_sma", "sector_rotation", "vix_term",
        "put_call",
    } <= ids  # fmt: skip
    assert all(c.causal and c.reference for c in PACKS)


@pytest.mark.parametrize("cls", PACKS, ids=lambda c: c.id)
def test_declared_outputs_and_no_infinities(cls: type) -> None:
    out = FULL[cls.id]
    assert list(out.columns) == cls.outputs and out.index.equals(BARS.index)
    assert not np.isinf(out.to_numpy()).any()
    assert out.notna().any().any()


@pytest.mark.parametrize("cls", PACKS, ids=lambda c: c.id)
@given(t=st.integers(min_value=1, max_value=len(BARS)))
@SET
def test_prefix_invariance(cls: type, t: int) -> None:
    part = cls().run(BARS.iloc[:t], CTX)
    np.testing.assert_allclose(
        part.iloc[-1].to_numpy(), FULL[cls.id].iloc[t - 1].to_numpy(), rtol=1e-9, atol=1e-12,
        equal_nan=True,
    )  # fmt: skip


@pytest.mark.parametrize("cls", PACKS, ids=lambda c: c.id)
@given(seed=st.integers(0, 1000), t=st.integers(min_value=300, max_value=len(BARS) - 2))
@SET
def test_shuffle_future(cls: type, seed: int, t: int) -> None:
    """Randomising the future of the frame, the benchmark and every universe symbol changes
    nothing at or before t."""
    ctx = IndicatorContext(
        calendar="xnys", symbol="AAPL", context=CTX.context,
        benchmark=shuffle_tail(CTX.benchmark, t, seed),
        universe={k: shuffle_tail(v, t, seed + 1) for k, v in CTX.universe.items()},
    )  # fmt: skip
    a = cls().run(shuffle_tail(BARS, t, seed), ctx).iloc[: t + 1].to_numpy()
    np.testing.assert_allclose(
        a, FULL[cls.id].iloc[: t + 1].to_numpy(), rtol=1e-9, atol=1e-12, equal_nan=True
    )


def test_relative_strength_is_ratio_to_benchmark() -> None:
    out = FULL["rs_sector"]
    bc = CTX.benchmark["close"].reindex(BARS.index).ffill(limit=3)
    assert out["rs_line"].iloc[50] == pytest.approx(BARS["close"].iloc[50] / bc.iloc[50])
    n = 60
    assert out["rs_ret"].iloc[100] == pytest.approx(
        BARS["close"].iloc[100] / BARS["close"].iloc[100 - n] - bc.iloc[100] / bc.iloc[100 - n]
    )
    none = get_indicator("rs_sector").run(BARS, IndicatorContext(calendar="xnys"))
    assert none.isna().all().all()  # no benchmark: NaN, never a made-up value


def test_earnings_reaction_bar_gap_and_visibility() -> None:
    out = FULL["earnings_effect"]
    r = 301  # released 21:05 UTC after bar 300 closed: the next bar is the reaction bar
    assert np.isnan(out["days_since"].iloc[299]) and np.isnan(out["days_since"].iloc[300])
    assert out["days_since"].iloc[r] == 0 and out["days_since"].iloc[r + 5] == 5
    atr = get_indicator("atr").run(BARS)["atr"].iloc[r - 1]
    gap = (BARS["open"].iloc[r] - BARS["close"].iloc[r - 1]) / atr
    assert out["gap_atr"].iloc[r] == pytest.approx(gap, rel=1e-6)
    assert out["gap_atr"].iloc[r + 3] == out["gap_atr"].iloc[r]  # latched until the next release
    vmean = BARS["volume"].iloc[r - 20 : r].mean()
    assert out["rvol"].iloc[r] == pytest.approx(BARS["volume"].iloc[r] / vmean, rel=1e-6)


def test_days_to_next_uses_only_dates_already_announced() -> None:
    out = FULL["earnings_effect"]["days_to_next"]
    # the second date (bar 560) was announced with the first release (bar 300): known from then on
    assert out.iloc[301] == pytest.approx(
        (pd.Timestamp(f"{_day(560)}T11:00:00Z") - BARS["close_ts"].iloc[301]).days
        + (pd.Timestamp(f"{_day(560)}T11:00:00Z") - BARS["close_ts"].iloc[301]).seconds / 86400,
        abs=1e-9,
    )
    assert out.iloc[100] != out.iloc[100]  # nothing announced yet at bar 100
    third_known = FULL["earnings_effect"]["days_to_next"].iloc[561]
    assert third_known > 0  # the third date (bar 900) became known at bar 560


def test_short_interest_waits_for_publication() -> None:
    out = FULL["short_interest"]
    assert np.isnan(out["short_interest"].iloc[107]) and out["short_interest"].iloc[108] == 1e6
    assert out["days_to_cover"].iloc[207] == 2.0 and out["days_to_cover"].iloc[208] == 4.0


def test_short_interest_estimates_days_to_cover_from_volume() -> None:
    ctx = IndicatorContext(calendar="xnys", context={"SI": CTX.context["SI"]})
    out = get_indicator("short_interest").run(BARS, ctx)
    avgv = BARS["volume"].rolling(20, min_periods=10).mean().iloc[120]
    assert out["days_to_cover"].iloc[120] == pytest.approx(1e6 / avgv)


def test_insider_buying_counts_a_rolling_window_from_acceptance() -> None:
    out = FULL["insider_buying"]
    assert out["buy_count"].iloc[399] == 0 and out["buy_count"].iloc[401] == 1
    assert out["buy_value"].iloc[412] == pytest.approx(3e5) and out["buy_count"].iloc[412] == 2
    assert out["buy_count"].iloc[499] == 0  # more than 90 calendar days later
    assert out["buy_count"].iloc[701] == 1 and out["buy_value"].iloc[701] == pytest.approx(5e4)


def test_float_turnover_needs_share_counts() -> None:
    assert FULL["float_turnover"]["turnover"].iloc[5] == pytest.approx(BARS["volume"].iloc[5] / 5e7)
    empty = get_indicator("float_turnover").run(BARS, IndicatorContext(calendar="xnys"))
    assert empty["turnover"].isna().all()


def _flat_universe(
    n_sym: int, n: int = 300, up: bool = True
) -> tuple[pd.DataFrame, IndicatorContext]:
    idx = pd.date_range("2021-01-04", periods=n, freq="B", tz="UTC")
    mk = lambda k: pd.DataFrame(  # noqa: E731
        {
            "open": 100.0, "high": 101.0, "low": 99.0,
            "close": (100 + np.arange(n) * 0.1 * (1 + k)) if up else (200 - np.arange(n) * 0.1),
            "volume": 1000.0 * (1 + k), "close_ts": idx + pd.Timedelta(hours=21),
        },
        index=idx,
    )  # fmt: skip
    uni = {f"S{k}": mk(k) for k in range(1, n_sym)}
    return mk(0), IndicatorContext(calendar="xnys", symbol="S0", universe=uni)


def test_breadth_all_rising_universe() -> None:
    bars, ctx = _flat_universe(8)
    pa = get_indicator("pct_above_sma").run(bars, ctx)
    assert pa["above20"].iloc[-1] == 100.0 and pa["above200"].iloc[-1] == 100.0
    assert np.isnan(pa["above200"].iloc[100])  # no 200-bar SMA yet
    hl = get_indicator("new_highs_lows").run(bars, ctx)
    assert hl["net"].iloc[-1] == 8 and hl["net_pct"].iloc[-1] == 100.0
    down, dctx = _flat_universe(8, up=False)
    hl2 = get_indicator("new_highs_lows").run(down, dctx)
    assert hl2["net"].iloc[-1] == -8
    trin = get_indicator("trin").run(bars, ctx)["trin"]
    assert np.isnan(trin.iloc[-1])  # no decliners: the ratio is undefined, not a guess


def test_trin_known_value() -> None:
    idx = pd.date_range("2021-01-04", periods=3, freq="B", tz="UTC")

    def bars(close: list[float], vol: float) -> pd.DataFrame:
        return pd.DataFrame(
            {"open": close, "high": close, "low": close, "close": close, "volume": vol,
             "close_ts": idx + pd.Timedelta(hours=21)}, index=idx,
        )  # fmt: skip

    ctx = IndicatorContext(
        symbol="A",
        universe={
            "B": bars([10, 11, 12], 100.0), "C": bars([10, 11, 12], 100.0),
            "D": bars([10, 9, 8], 300.0), "E": bars([10, 9, 8], 100.0),
        },
    )  # fmt: skip
    out = get_indicator("trin", min_symbols=2).run(bars([10, 11, 12], 100.0), ctx)
    # advancers A, B, C (volume 300) and decliners D, E (volume 400): (3 / 2) / (300 / 400)
    assert out["trin"].iloc[-1] == pytest.approx((3 / 2) / (300 / 400))


def test_min_symbols_guards_a_thin_universe() -> None:
    bars, ctx = _flat_universe(3)
    assert get_indicator("pct_above_sma").run(bars, ctx)["above20"].isna().all()
    assert get_indicator("mcclellan").run(bars, ctx)["oscillator"].isna().all()


def test_mcclellan_oscillator_follows_net_advances() -> None:
    bars, ctx = _flat_universe(8)
    up = get_indicator("mcclellan").run(bars, ctx)
    assert np.isnan(up["oscillator"].iloc[30])
    flip_bars, flip_ctx = _flat_universe(8)
    for v in flip_ctx.universe.values():  # advancers turn into decliners after bar 150
        c = v["close"].to_numpy().copy()
        c[150:] = c[150] - np.arange(len(c) - 150) * 0.5
        v["close"] = c
    c0 = flip_bars["close"].to_numpy().copy()
    c0[150:] = c0[150] - np.arange(len(c0) - 150) * 0.5
    flip_bars["close"] = c0
    out = get_indicator("mcclellan").run(flip_bars, flip_ctx)
    assert abs(out["oscillator"].iloc[149]) < 1e-9  # steady breadth: both EMAs equal
    assert out["oscillator"].iloc[170] < out["oscillator"].iloc[149]


def test_sector_rotation_ranks_sector_excess_returns() -> None:
    out = FULL["sector_rotation"]
    sec = [s for s in ("XLK", "XLF", "XLE", "SMH") if s in CTX.universe]
    bc = CTX.benchmark["close"].reindex(BARS.index).ffill(limit=3)
    ex = [
        CTX.universe[s]["close"].reindex(BARS.index).ffill(limit=3).pct_change(60).iloc[200]
        - bc.pct_change(60).iloc[200]
        for s in sec
    ]
    assert out["rs_top"].iloc[200] == pytest.approx(max(ex)) and out["n_sectors"].iloc[200] == 4
    assert out["rs_bottom"].iloc[200] == pytest.approx(min(ex))


def test_vix_term_structure_and_put_call() -> None:
    v = FULL["vix_term"].iloc[50]
    assert v["vix9d_vix"] == pytest.approx(12 / 14) and v["vix_vix3m"] == pytest.approx(14 / 16)
    assert v["vix3m_vix6m"] == pytest.approx(16 / 18) and v["backwardation"] == 0.0
    inv = IndicatorContext(
        calendar="xnys",
        context={"VIX": series([_day(1)], [30.0]), "VIX3M": series([_day(1)], [25.0])},
    )
    assert get_indicator("vix_term").run(BARS, inv)["backwardation"].iloc[50] == 1.0
    pc = FULL["put_call"]
    assert pc["pcr"].iloc[20] == pytest.approx(
        0.8 + 0.01 * 20
    )  # bar 20 sees the observation of its own day
    assert pc["pcr"].iloc[300] == pytest.approx(0.8 + 0.01 * 39)  # last stored value, carried
