"""`pro` pack reference tests: hand fixtures and independent slow implementations."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from tests.helpers import make_bars
from yourtradinghelp.features.base import IndicatorContext, IndicatorError
from yourtradinghelp.features.registry import get_indicator

END = pd.Timestamp("2022-06-30").date()
BARS = make_bars(end=END).set_index("ts", drop=False)
BENCH = make_bars(seed=99, end=END).set_index("ts", drop=False)
CTX = IndicatorContext(benchmark=BENCH)
O, H, LO, C, V = (BARS[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))


def run(ind: str, df: pd.DataFrame = BARS, **p: object) -> pd.DataFrame:
    return get_indicator(ind, **p).run(df, CTX)


def mk(close: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(close), freq="D", tz="UTC")
    c = np.array(close, dtype=float)
    return pd.DataFrame(
        {"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 100.0}, index=idx
    )


def test_kama_matches_reference_and_er_limits() -> None:
    n, fast, slow = 10, 2, 30
    k = np.full(len(C), np.nan)
    er = np.full(len(C), np.nan)
    k_prev = C[n - 1]
    for i in range(n, len(C)):
        vol = np.abs(np.diff(C[i - n : i + 1])).sum()
        er[i] = abs(C[i] - C[i - n]) / vol if vol > 0 else 0.0
        sc = (er[i] * (2 / (fast + 1) - 2 / (slow + 1)) + 2 / (slow + 1)) ** 2
        k_prev = k_prev + sc * (C[i] - k_prev)
        k[i] = k_prev
    o = run("kama")
    np.testing.assert_allclose(o["kama"], k, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(o["er"], er, rtol=1e-12, equal_nan=True)
    trend = run("kama", mk([float(x) for x in range(1, 40)]))
    assert trend["er"].dropna().eq(1.0).all()  # a straight line is perfectly efficient
    zig = run("kama", mk([10.0, 11.0] * 20))
    assert zig["er"].dropna().max() < 0.2


def test_hma_matches_reference() -> None:
    def wma(x: np.ndarray, n: int) -> float:
        return float((x[-n:] * np.arange(1, n + 1)).sum() / (n * (n + 1) / 2))

    n = 21
    raw = np.array([2 * wma(C[: i + 1], n // 2) - wma(C[: i + 1], n) for i in range(n - 1, len(C))])
    m = int(math.sqrt(n))
    exp = np.full(len(C), np.nan)
    for j in range(m - 1, len(raw)):
        exp[n - 1 + j] = wma(raw[: j + 1], m)
    np.testing.assert_allclose(run("hma")["hma"], exp, rtol=1e-10, equal_nan=True)


def test_kalman_tracks_a_linear_trend() -> None:
    d = mk([100 + 0.5 * i for i in range(200)])
    o = run("kalman_trend", d)
    assert o["slope"].iloc[-1] == pytest.approx(0.5, abs=0.05)
    assert o["level"].iloc[-1] == pytest.approx(199.5, abs=0.5)
    assert (o["band"].dropna() > 0).all()


def test_vol_estimators_match_reference() -> None:
    n, p = 20, 252
    ln = np.log
    park = np.full(len(C), np.nan)
    gk = np.full(len(C), np.nan)
    rs = np.full(len(C), np.nan)
    yz = np.full(len(C), np.nan)
    for i in range(n - 1, len(C)):
        s = slice(i - n + 1, i + 1)
        park[i] = math.sqrt(np.mean(ln(H[s] / LO[s]) ** 2) / (4 * math.log(2)) * p)
        gk[i] = math.sqrt(
            max(
                np.mean(0.5 * ln(H[s] / LO[s]) ** 2 - (2 * math.log(2) - 1) * ln(C[s] / O[s]) ** 2),
                0,
            )
            * p
        )
        rst = ln(H[s] / C[s]) * ln(H[s] / O[s]) + ln(LO[s] / C[s]) * ln(LO[s] / O[s])
        rs[i] = math.sqrt(max(np.mean(rst), 0) * p)
        if i >= n:
            on = ln(O[s] / C[i - n : i])
            oc = ln(C[s] / O[s])
            k = 0.34 / (1.34 + (n + 1) / (n - 1))
            yz[i] = math.sqrt(
                max(on.var(ddof=1) + k * oc.var(ddof=1) + (1 - k) * np.mean(rst), 0) * p
            )
    np.testing.assert_allclose(run("parkinson")["vol"], park, rtol=1e-9, equal_nan=True)
    np.testing.assert_allclose(run("garman_klass")["vol"], gk, rtol=1e-9, equal_nan=True)
    np.testing.assert_allclose(run("rogers_satchell")["vol"], rs, rtol=1e-9, equal_nan=True)
    np.testing.assert_allclose(run("yang_zhang")["vol"], yz, rtol=1e-9, equal_nan=True)


def test_estimators_recover_known_volatility() -> None:
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, 3000)
    c = 100 * np.exp(np.cumsum(r))
    o = np.concatenate([[100], c[:-1]])
    hi = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.003, 3000)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.003, 3000)))
    idx = pd.date_range("2010-01-01", periods=3000, freq="D", tz="UTC")
    d = pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": 1.0}, index=idx)
    for ind in ("yang_zhang", "rogers_satchell", "garman_klass"):
        assert run(ind, d, n=200)["vol"].iloc[-1] == pytest.approx(0.01 * math.sqrt(252), rel=0.35)


def test_ewma_vol_hand_computed() -> None:
    c = [100.0, 101.0, 100.0]
    d = mk(c)
    r1, r2 = math.log(101 / 100), math.log(100 / 101)
    var1 = r1**2
    var2 = 0.94 * var1 + 0.06 * r2**2
    o = run("ewma_vol", d)["vol"]
    assert o.iloc[1] == pytest.approx(math.sqrt(var1 * 252)) and o.iloc[2] == pytest.approx(
        math.sqrt(var2 * 252)
    )


def test_rvol_excludes_current_bar() -> None:
    d = mk([10.0] * 25)
    d["volume"] = [100.0] * 24 + [300.0]
    assert run("rvol", d, n=20)["rvol"].iloc[-1] == pytest.approx(3.0)
    d["volume"] = 0.0
    assert run("rvol", d, n=20)["rvol"].iloc[-1] == 1.0


def test_rolling_vwap_reference_and_zero_volume() -> None:
    tp = (H + LO + C) / 3
    exp = np.array(
        [np.nan] * 19
        + [
            (tp[i - 19 : i + 1] * V[i - 19 : i + 1]).sum() / V[i - 19 : i + 1].sum()
            for i in range(19, len(C))
        ]
    )
    o = run("rolling_vwap")
    np.testing.assert_allclose(o["vwap"], exp, rtol=1e-9, equal_nan=True)
    np.testing.assert_allclose(o["dist"].iloc[19:], C[19:] / exp[19:] - 1, rtol=1e-9, atol=1e-12)
    d = mk([10.0] * 30)
    d["volume"] = 0.0
    assert np.isfinite(run("rolling_vwap", d)["vwap"].iloc[-1])


def test_anchored_vwap_year_start_and_high52() -> None:
    tp = (H + LO + C) / 3
    o = run("anchored_vwap")
    yrs = BARS.index.year.to_numpy()
    for i in (300, 400, 500, len(C) - 1):
        a = int(np.flatnonzero(yrs == yrs[i])[0])
        assert o["year_start"].iloc[i] == pytest.approx(
            (tp[a : i + 1] * V[a : i + 1]).sum() / V[a : i + 1].sum()
        )
        lo = max(0, i - 251)
        hi_a = lo + int(np.argmax(H[lo : i + 1]))
        assert o["high52"].iloc[i] == pytest.approx(
            (tp[hi_a : i + 1] * V[hi_a : i + 1]).sum() / V[hi_a : i + 1].sum()
        )
    assert o.iloc[251:].notna().all().all()


def test_anchored_vwap_swing_low_waits_for_confirmation() -> None:
    low = [10, 9, 8, 7, 6, 5, 6, 7, 8, 9, 10, 11, 12.0]  # pivot low at index 5
    c = np.array(low) + 0.5
    idx = pd.date_range("2024-01-01", periods=len(c), freq="D", tz="UTC")
    d = pd.DataFrame({"open": c, "high": c + 1, "low": low, "close": c, "volume": 10.0}, index=idx)
    o = get_indicator("anchored_vwap", swing=3, lookback=2).compute(d, IndicatorContext())
    tp = (d["high"] + d["low"] + d["close"]) / 3
    # at bar 7 the pivot (index 5) is not confirmed yet (needs 3 later bars: bar 8)
    assert o["swing_low"].iloc[7] == pytest.approx(tp.iloc[0:8].mean())
    assert o["swing_low"].iloc[8] == pytest.approx(tp.iloc[5:9].mean())


def test_volume_profile_hand_checked() -> None:
    # 4 identical bars in [0, 10] with all volume equally spread: profile is flat, POC is the first bin
    idx = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    d = pd.DataFrame(
        {"open": 5.0, "high": 10.0, "low": 0.0, "close": 5.0, "volume": 10.0}, index=idx
    )
    o = get_indicator("volume_profile", n=4, bins=5, value_area=0.7).compute(d, IndicatorContext())
    assert o["val"].iloc[-1] <= o["poc"].iloc[-1] <= o["vah"].iloc[-1]
    # concentrated: a bar with huge volume in a narrow range sets the POC
    d2 = pd.DataFrame(
        {
            "open": [5.0, 5.0],
            "high": [10.0, 3.1],
            "low": [0.0, 3.0],
            "close": [5.0, 3.05],
            "volume": [1.0, 1000.0],
        },
        index=idx[:2],
    )
    o2 = get_indicator("volume_profile", n=2, bins=10).compute(d2, IndicatorContext())
    assert 3.0 <= o2["poc"].iloc[-1] <= 4.0
    full = run("volume_profile").dropna()
    assert (full["val"] <= full["poc"] + 1e-9).all() and (full["poc"] <= full["vah"] + 1e-9).all()


def test_rs_line_needs_benchmark_and_matches_reference() -> None:
    with pytest.raises(IndicatorError, match="benchmark"):
        get_indicator("rs_line").run(BARS)
    o = run("rs_line")
    rs = C / BENCH["close"].reindex(BARS.index).to_numpy()
    np.testing.assert_allclose(o["rs"].iloc[251:], rs[251:], rtol=1e-12)
    m = (rs / pd.Series(rs).rolling(252).mean() - 1) * 100
    np.testing.assert_allclose(o["mansfield"].iloc[251:], m.iloc[251:], rtol=1e-9)


def test_tsmom_reference() -> None:
    o = run("tsmom")
    i = len(C) - 1
    mom = C[i - 21] / C[i - 252] - 1
    vol = np.diff(np.log(C))[i - 252 : i].std(ddof=1) * math.sqrt(252)
    assert o["mom"].iloc[i] == pytest.approx(mom) and o["vol"].iloc[i] == pytest.approx(vol)
    assert o["score"].iloc[i] == pytest.approx(mom / vol)
    assert o.iloc[:252].isna().all().all()
