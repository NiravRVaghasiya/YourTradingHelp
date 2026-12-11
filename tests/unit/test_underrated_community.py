"""`underrated` and `community` packs plus the redundancy report."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from tests.helpers import make_bars
from yourtradinghelp.features.base import IndicatorContext
from yourtradinghelp.features.redundancy import dedupe_columns, indicator_matrix, redundancy_report
from yourtradinghelp.features.registry import get_indicator, list_indicators

END = pd.Timestamp("2022-06-30").date()
BARS = make_bars(end=END).set_index("ts", drop=False)
CTX = IndicatorContext(benchmark=make_bars(seed=99, end=END).set_index("ts", drop=False))
H, LO, C, V = (BARS[k].to_numpy() for k in ("high", "low", "close", "volume"))


def run(ind: str, df: pd.DataFrame = BARS, **p: object) -> pd.DataFrame:
    return get_indicator(ind, **p).run(df, CTX)


def line(vals: list[float]) -> pd.DataFrame:
    c = np.array(vals, dtype=float)
    idx = pd.date_range("2024-01-01", periods=len(c), freq="D", tz="UTC")
    return pd.DataFrame(
        {"open": c, "high": c + 0.5, "low": c - 0.5, "close": c, "volume": 100.0}, index=idx
    )


def test_pack_sizes() -> None:
    assert (
        len(list_indicators(pack="underrated")) >= 8 and len(list_indicators(pack="community")) >= 5
    )
    assert all(c.causal for c in list_indicators())


def test_hurst_separates_trending_from_mean_reverting() -> None:
    rng = np.random.default_rng(0)
    n = 1500
    walk = 100 + np.cumsum(rng.normal(0, 1, n))
    trend = 100 + np.cumsum(0.3 + rng.normal(0, 0.2, n))
    mean_rev = 100 + rng.normal(0, 1, n)  # white noise level: strongly anti-persistent in changes
    h_walk = run("hurst", line(list(np.exp(np.cumsum(rng.normal(0, 0.01, n))) * 100)))[
        "hurst"
    ].iloc[-1]
    assert run("hurst", line(list(trend)), n=256)["hurst"].iloc[-1] > 0.6
    assert run("hurst", line(list(mean_rev)), n=256)["hurst"].iloc[-1] < 0.4
    assert 0.35 < h_walk < 0.7 and walk[0] > 0


def test_variance_ratio_reference_and_flat() -> None:
    lc = np.log(C)
    r1 = np.diff(lc)
    n, q = 252, 5
    i = len(C) - 1
    rq = lc[q:] - lc[:-q]
    exp = rq[-n:].var(ddof=1) / (q * r1[-n:].var(ddof=1))
    assert run("variance_ratio")["vr"].iloc[i] == pytest.approx(exp)
    assert run("variance_ratio", line([10.0] * 300))["vr"].iloc[-1] == 1.0


def test_choppiness_reference_and_limits() -> None:
    n = 14
    tr = np.array(
        [max(H[i] - LO[i], abs(H[i] - C[i - 1]), abs(LO[i] - C[i - 1])) for i in range(1, len(C))]
    )
    i = 200
    exp = (
        100
        * math.log10(
            tr[i - n : i].sum() / (H[i - n + 1 : i + 1].max() - LO[i - n + 1 : i + 1].min())
        )
        / math.log10(n)
    )
    assert run("choppiness")["chop"].iloc[i] == pytest.approx(exp)
    trend = run("choppiness", line([100 + 3.0 * k for k in range(60)]))["chop"].dropna()
    assert trend.max() < 38.2  # a clean trend is far below the 38.2 cut
    assert run("choppiness", line([100.0] * 40))["chop"].iloc[-1] == pytest.approx(
        100 * math.log10(14 * 1.0 / 1.0) / math.log10(14), abs=1e-9
    )


def test_slope_tstat_matches_ols() -> None:
    n = 63
    y = np.log(C[-n:])
    t = np.arange(n)
    b, a = np.polyfit(t, y, 1)
    se = math.sqrt(((y - (a + b * t)) ** 2).sum() / (n - 2) / ((t - t.mean()) ** 2).sum())
    o = run("slope_tstat")
    assert o["tstat"].iloc[-1] == pytest.approx(b / se, rel=1e-8) and o["slope"].iloc[
        -1
    ] == pytest.approx(b, rel=1e-8)
    assert run("slope_tstat", line([100 * 1.01**k for k in range(100)]))["tstat"].iloc[-1] > 1e3


def test_perm_entropy_limits() -> None:
    inc = run("perm_entropy", line([float(k) for k in range(100)]))["pe"].dropna()
    assert inc.eq(0.0).all()
    rng = np.random.default_rng(3)
    noise = run("perm_entropy", line(list(100 + rng.normal(0, 1, 800))), n=300)["pe"].iloc[-1]
    assert noise > 0.95
    assert run("perm_entropy")["pe"].dropna().between(0, 1).all()


def test_dist_52w_high_amihud_ulcer() -> None:
    i = len(C) - 1
    assert run("dist_52w_high")["dist"].iloc[i] == pytest.approx(
        C[i] / H[i - 251 : i + 1].max() - 1
    )
    r = np.abs(np.diff(C)) / C[:-1]
    exp = np.mean(r[-20:] / (C[-20:] * V[-20:])) * 1e6
    assert run("amihud")["illiq"].iloc[i] == pytest.approx(exp)
    n = 14
    dd = [100 * (C[j] / C[j - n + 1 : j + 1].max() - 1) for j in range(i - n + 1, i + 1)]
    assert run("ulcer")["ulcer"].iloc[i] == pytest.approx(math.sqrt(np.mean(np.square(dd))))
    assert run("ulcer", line([100 + k for k in range(80)]))["ulcer"].iloc[-1] == 0.0


def test_alma_zlema_vortex_references() -> None:
    n, off, sig = 9, 0.85, 6.0
    m, s = off * (n - 1), n / sig
    w = np.exp(-((np.arange(n) - m) ** 2) / (2 * s * s))
    w /= w.sum()
    assert run("alma")["alma"].iloc[-1] == pytest.approx(float((C[-n:] * w).sum()))
    flat = run("zlema", line([5.0] * 60))["zlema"].dropna()
    assert (flat == 5.0).all()
    lag = (20 - 1) // 2
    data = 2 * C - np.concatenate([[np.nan] * lag, C[:-lag]])
    k = 2 / 21
    e = np.nanmean(data[lag : lag + 20])
    for v in data[lag + 20 :]:
        e = k * v + (1 - k) * e
    assert run("zlema")["zlema"].iloc[-1] == pytest.approx(e)
    i, nn = len(C) - 1, 14
    tr = np.array(
        [
            max(H[j] - LO[j], abs(H[j] - C[j - 1]), abs(LO[j] - C[j - 1]))
            for j in range(i - nn + 1, i + 1)
        ]
    )
    vp = np.abs(H[i - nn + 1 : i + 1] - LO[i - nn : i])
    vm = np.abs(LO[i - nn + 1 : i + 1] - H[i - nn : i])
    o = run("vortex")
    assert o["vi_plus"].iloc[i] == pytest.approx(vp.sum() / tr.sum()) and o["vi_minus"].iloc[
        i
    ] == pytest.approx(vm.sum() / tr.sum())


def test_fisher_reference_and_start_forgotten() -> None:
    n = 10
    hl2 = (H + LO) / 2
    v = f = 0.0
    exp = []
    for i in range(n - 1, len(C)):
        hh, ll = H[i - n + 1 : i + 1].max(), LO[i - n + 1 : i + 1].min()
        v = min(0.999, max(-0.999, 0.66 * 2 * ((hl2[i] - ll) / (hh - ll) - 0.5) + 0.67 * v))
        f = 0.5 * math.log((1 + v) / (1 - v)) + 0.5 * f
        exp.append(f)
    full = run("fisher")
    np.testing.assert_allclose(full["fisher"].iloc[n - 1 :], exp, rtol=1e-12)
    late = run("fisher", BARS.iloc[100:])
    assert late["fisher"].iloc[-1] == pytest.approx(
        full["fisher"].iloc[-1], abs=1e-6
    )  # the zero start decays away


def test_wavetrend_flat_and_shape() -> None:
    o = run("wavetrend")
    assert o["wt1"].dropna().abs().max() < 200
    flat = run("wavetrend", line([50.0] * 80))
    assert flat["wt1"].dropna().eq(0.0).all()


def test_redundancy_clusters_group_near_duplicates() -> None:
    m = indicator_matrix(BARS, CTX)
    assert m.shape[1] > 60
    rep = redundancy_report(m, 0.85)
    flat = {c for g in rep.clusters for c in g}
    # SMA and EMA of the same length and Donchian mid are the same series to rank correlation
    assert {"sma.sma", "ema.ema"} <= flat
    assert any({"sma.sma", "ema.ema"} <= set(g) for g in rep.clusters)
    assert all(
        g[0].split(".")[0] in {c.id for c in list_indicators(pack="core")} or len(g) == 1
        for g in rep.clusters
        if "sma.sma" in g
    )
    kept = dedupe_columns(rep)
    assert len(kept) < len(rep.columns) and len(set(kept)) == len(kept)
    # each cluster contributes exactly its first element
    for g in rep.clusters:
        assert g[0] in kept and not set(g[1:]) & set(kept)
    assert rep.as_dict()["threshold"] == 0.85
