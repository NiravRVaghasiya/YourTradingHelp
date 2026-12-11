"""Indicator reference tests: hand-computed fixtures plus independent slow implementations."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from tests.helpers import make_bars
from yourtradinghelp.features.base import (
    IndicatorContext,
    IndicatorError,
    feature,
    register_indicator,
)
from yourtradinghelp.features.base import registry as base_registry
from yourtradinghelp.features.pipeline import FeatureStore
from yourtradinghelp.features.registry import get_indicator, list_indicators

# packs built before Week 6 run the daily-bar contract tests; later packs have their own (test_pack_g.py)
LEGACY = [c for c in list_indicators() if c.pack in {"core", "pro", "underrated", "community"}]

BARS = make_bars(end=pd.Timestamp("2021-06-30").date()).set_index(
    "ts", drop=False
)  # ~380 daily bars
CTX = IndicatorContext(
    benchmark=make_bars(seed=99, end=pd.Timestamp("2021-06-30").date()).set_index("ts", drop=False)
)
H, LO, C, V = (BARS[k].to_numpy() for k in ("high", "low", "close", "volume"))
NAN = float("nan")


def run(ind_id: str, df: pd.DataFrame = BARS, **p: object) -> pd.DataFrame:
    return get_indicator(ind_id, **p).run(df)


def mk(close: list[float], **cols: list[float]) -> pd.DataFrame:
    n = len(close)
    d = {
        "open": close, "high": [x + 1 for x in close], "low": [x - 1 for x in close],
        "close": close, "volume": [100.0] * n,
    }  # fmt: skip
    d.update(cols)
    return pd.DataFrame(d, index=pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC"))


# ---- hand-computed fixtures --------------------------------------------------------------
def test_sma_hand_computed() -> None:
    out = run("sma", mk([1, 2, 3, 4, 5, 6]), n=3)["sma"].tolist()
    assert out[:2] == [pytest.approx(NAN, nan_ok=True)] * 2 and math.isnan(out[0])
    assert out[2:] == [2.0, 3.0, 4.0, 5.0]


def test_ema_seed_and_recursion() -> None:
    out = run("ema", mk([2, 4, 6, 8, 10]), n=3)["ema"].tolist()
    # seed = mean(2,4,6) = 4; alpha = 0.5: 0.5*8+0.5*4 = 6; 0.5*10+0.5*6 = 8
    assert out[2:] == [4.0, 6.0, 8.0]


def test_roc_percent() -> None:
    out = run("roc", mk([100, 110, 121]), n=1)["roc"].tolist()
    assert out[1] == pytest.approx(10.0) and out[2] == pytest.approx(10.0)


def test_donchian_includes_current_bar() -> None:
    d = mk([10, 12, 11, 13, 9])  # highs 11,13,12,14,10; lows 9,11,10,12,8
    o = run("donchian", d, n=3)
    assert o["upper"].tolist()[2:] == [13.0, 14.0, 14.0]
    assert o["lower"].tolist()[2:] == [9.0, 10.0, 8.0]


def test_williams_r_and_flat_range() -> None:
    d = mk([10, 12, 11])  # HH=13, LL=9, close=11 -> -100*(13-11)/4 = -50
    assert run("williams_r", d, n=3)["williams_r"].iloc[-1] == pytest.approx(-50.0)
    flat = mk([5.0] * 4, high=[5.0] * 4, low=[5.0] * 4)
    assert run("williams_r", flat, n=3)["williams_r"].iloc[-1] == -50.0


def test_obv_and_ad_hand_computed() -> None:
    d = mk([10, 11, 11, 9], volume=[5.0, 10.0, 7.0, 3.0])
    assert run("obv", d)["obv"].tolist() == [0.0, 10.0, 10.0, 7.0]
    # CLV for open=close bars with high=c+1, low=c-1 is 0 -> A/D stays 0
    assert run("ad_line", d)["ad"].tolist() == [0.0] * 4


def test_rsi_limits() -> None:
    up = run("rsi", mk([float(x) for x in range(1, 40)]), n=14)["rsi"]
    assert up.dropna().eq(100.0).all()
    flat = run("rsi", mk([5.0] * 30), n=14)["rsi"]
    assert flat.dropna().eq(50.0).all()
    down = run("rsi", mk([float(x) for x in range(40, 1, -1)]), n=14)["rsi"]
    assert down.dropna().eq(0.0).all()


def test_bollinger_flat_and_symmetry() -> None:
    o = run("bbands", mk([5.0] * 25), n=20, k=2.0)
    assert o["pct_b"].dropna().eq(0.5).all() and o["bandwidth"].dropna().eq(0.0).all()
    o = run("bbands", BARS, n=20, k=2.0).dropna()
    assert ((o["upper"] - o["mid"]) - (o["mid"] - o["lower"])).abs().max() < 1e-9


# ---- independent slow reference implementations ------------------------------------------
def ref_ema(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    out[n - 1] = x[:n].mean()
    for i in range(n, len(x)):
        out[i] = 2 / (n + 1) * x[i] + (1 - 2 / (n + 1)) * out[i - 1]
    return out


def ref_wilder_atr(n: int) -> np.ndarray:
    tr = [max(H[i] - LO[i], abs(H[i] - C[i - 1]), abs(LO[i] - C[i - 1])) for i in range(1, len(C))]
    out = np.full(len(C), np.nan)
    out[n] = np.mean(tr[:n])
    for i in range(n + 1, len(C)):
        out[i] = (out[i - 1] * (n - 1) + tr[i - 1]) / n
    return out


def ref_rsi(close: np.ndarray, n: int) -> np.ndarray:
    d = np.diff(close)
    g, l_ = np.maximum(d, 0), np.maximum(-d, 0)
    ag, al = g[:n].mean(), l_[:n].mean()
    out = np.full(len(close), np.nan)
    out[n] = 100 - 100 / (1 + ag / al)
    for i in range(n, len(d)):
        ag, al = (ag * (n - 1) + g[i]) / n, (al * (n - 1) + l_[i]) / n
        out[i + 1] = 100 - 100 / (1 + ag / al)
    return out


def close_arr(a: pd.Series | np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=float)


def test_ema_matches_reference() -> None:
    np.testing.assert_allclose(run("ema", n=20)["ema"], ref_ema(C, 20), rtol=1e-12, equal_nan=True)


def test_macd_matches_reference() -> None:
    line = ref_ema(C, 12) - ref_ema(C, 26)
    sig = np.full(len(C), np.nan)
    sig[25 + 8] = line[25:34].mean()
    for i in range(34, len(C)):
        sig[i] = 0.2 * line[i] + 0.8 * sig[i - 1]
    o = run("macd")
    np.testing.assert_allclose(o["macd"].iloc[33:], line[33:], rtol=1e-12)
    np.testing.assert_allclose(o["signal"].iloc[33:], sig[33:], rtol=1e-12)
    np.testing.assert_allclose(o["hist"].iloc[33:], (line - sig)[33:], rtol=1e-12, atol=1e-12)
    assert o.iloc[:33].isna().all().all()  # warmup = 26 + 9 - 1 = 34 -> first value at index 33


def test_atr_matches_reference() -> None:
    np.testing.assert_allclose(
        run("atr", n=14)["atr"], ref_wilder_atr(14), rtol=1e-12, equal_nan=True
    )


def test_rsi_matches_reference() -> None:
    np.testing.assert_allclose(run("rsi", n=14)["rsi"], ref_rsi(C, 14), rtol=1e-10, equal_nan=True)


def test_stochrsi_matches_reference() -> None:
    r = ref_rsi(C, 14)
    exp = np.full(len(C), np.nan)
    for i in range(27, len(C)):
        w = r[i - 13 : i + 1]
        exp[i] = 100 * (r[i] - w.min()) / (w.max() - w.min())
    np.testing.assert_allclose(run("stochrsi", n=14)["stochrsi"], exp, rtol=1e-9, equal_nan=True)


def test_stoch_matches_reference() -> None:
    raw = np.full(len(C), np.nan)
    for i in range(13, len(C)):
        hh, ll = H[i - 13 : i + 1].max(), LO[i - 13 : i + 1].min()
        raw[i] = 100 * (C[i] - ll) / (hh - ll)
    k = pd.Series(raw).rolling(3).mean()
    d = k.rolling(3).mean()
    o = run("stoch")
    w = 14 + 3 + 3 - 2  # warmup: every output is NaN until %D exists, even though %K is earlier
    assert o.iloc[: w - 1].isna().all().all()
    np.testing.assert_allclose(o["k"].iloc[w - 1 :], k.iloc[w - 1 :], rtol=1e-12)
    np.testing.assert_allclose(o["d"].iloc[w - 1 :], d.iloc[w - 1 :], rtol=1e-12)


def test_cci_matches_reference() -> None:
    tp = (H + LO + C) / 3
    exp = np.full(len(C), np.nan)
    for i in range(19, len(C)):
        w = tp[i - 19 : i + 1]
        exp[i] = (tp[i] - w.mean()) / (0.015 * np.abs(w - w.mean()).mean())
    np.testing.assert_allclose(run("cci")["cci"], exp, rtol=1e-9, equal_nan=True)


def test_zscore_matches_reference() -> None:
    exp = np.full(len(C), np.nan)
    for i in range(19, len(C)):
        w = C[i - 19 : i + 1]
        exp[i] = (C[i] - w.mean()) / w.std()
    np.testing.assert_allclose(run("zscore")["zscore"], exp, rtol=1e-9, equal_nan=True)


def test_keltner_matches_reference() -> None:
    mid, atr = ref_ema(C, 20), ref_wilder_atr(10)
    o = run("keltner")
    np.testing.assert_allclose(o["upper"].iloc[19:], (mid + 2 * atr)[19:], rtol=1e-12)
    np.testing.assert_allclose(o["lower"].iloc[19:], (mid - 2 * atr)[19:], rtol=1e-12)


def test_realized_vol_matches_reference() -> None:
    r = np.diff(np.log(C))
    exp = np.full(len(C), np.nan)
    for i in range(20, len(C)):
        exp[i] = r[i - 20 : i].std(ddof=1) * math.sqrt(252)
    np.testing.assert_allclose(run("realized_vol")["rv"], exp, rtol=1e-9, equal_nan=True)


def test_cmf_and_mfi_match_reference() -> None:
    clv = ((C - LO) - (H - C)) / (H - LO)
    cmf = np.full(len(C), np.nan)
    for i in range(19, len(C)):
        cmf[i] = (clv[i - 19 : i + 1] * V[i - 19 : i + 1]).sum() / V[i - 19 : i + 1].sum()
    np.testing.assert_allclose(run("cmf")["cmf"], cmf, rtol=1e-9, equal_nan=True)
    tp = (H + LO + C) / 3
    mfi = np.full(len(C), np.nan)
    for i in range(14, len(C)):
        pos = neg = 0.0
        for j in range(i - 13, i + 1):
            f = tp[j] * V[j]
            if tp[j] > tp[j - 1]:
                pos += f
            elif tp[j] < tp[j - 1]:
                neg += f
        mfi[i] = 100 - 100 / (1 + pos / neg)
    np.testing.assert_allclose(run("mfi")["mfi"], mfi, rtol=1e-9, equal_nan=True)


def test_adx_matches_reference() -> None:
    n = 14
    tr = np.array(
        [max(H[i] - LO[i], abs(H[i] - C[i - 1]), abs(LO[i] - C[i - 1])) for i in range(1, len(C))]
    )
    up, dn = H[1:] - H[:-1], LO[:-1] - LO[1:]
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)

    def sm(x: np.ndarray) -> np.ndarray:
        s = [x[:n].mean()]
        for v in x[n:]:
            s.append((s[-1] * (n - 1) + v) / n)
        return np.array(s)

    pdi, mdi = 100 * sm(pdm) / sm(tr), 100 * sm(mdm) / sm(tr)
    dx = 100 * np.abs(pdi - mdi) / (pdi + mdi)
    adx = sm(dx)
    o = run("adx")
    # pdi[k] belongs to bar n+k; outputs are NaN before warmup (2n), so compare from bar 2n-1
    np.testing.assert_allclose(o["plus_di"].iloc[2 * n - 1 :], pdi[n - 1 :], rtol=1e-10)
    np.testing.assert_allclose(o["minus_di"].iloc[2 * n - 1 :], mdi[n - 1 :], rtol=1e-10)
    np.testing.assert_allclose(o["adx"].iloc[2 * n - 1 :], adx, rtol=1e-10)


def test_aroon_matches_reference() -> None:
    n = 25
    up = np.full(len(C), np.nan)
    dn = np.full(len(C), np.nan)
    for i in range(n, len(C)):
        wh, wl = H[i - n : i + 1], LO[i - n : i + 1]
        since_h = n - max(k for k in range(n + 1) if wh[k] == wh.max())  # most recent tie
        since_l = n - max(k for k in range(n + 1) if wl[k] == wl.min())
        up[i], dn[i] = 100 * (n - since_h) / n, 100 * (n - since_l) / n
    o = run("aroon")
    np.testing.assert_allclose(o["aroon_up"], up, equal_nan=True)
    np.testing.assert_allclose(o["aroon_down"], dn, equal_nan=True)


def test_supertrend_matches_reference_and_flips() -> None:
    n, m = 10, 3.0
    atr = ref_wilder_atr(n)
    mid = (H + LO) / 2
    fu = fl = None
    st = np.full(len(C), np.nan)
    dr = np.full(len(C), np.nan)
    for i in range(n, len(C)):
        bu, bl = mid[i] + m * atr[i], mid[i] - m * atr[i]
        if i == n:
            fu, fl, d = bu, bl, (1 if C[i] > mid[i] else -1)
        else:
            fu = bu if (bu < fu or C[i - 1] > fu) else fu
            fl = bl if (bl > fl or C[i - 1] < fl) else fl
            d = (
                1
                if (dr[i - 1] < 0 and C[i] > fu)
                else (-1 if (dr[i - 1] > 0 and C[i] < fl) else dr[i - 1])
            )
        dr[i] = d
        st[i] = fl if d > 0 else fu
    o = run("supertrend")
    np.testing.assert_allclose(o["supertrend"], st, rtol=1e-10, equal_nan=True)
    np.testing.assert_array_equal(o["direction"].to_numpy(), dr)
    assert set(o["direction"].dropna()) == {1.0, -1.0}  # the synthetic series trends both ways


# ---- contract ----------------------------------------------------------------------------
def test_core_pack_has_about_twenty_indicators() -> None:
    core = list_indicators(pack="core")
    assert len(core) >= 20
    assert {c.id for c in core} >= {"sma", "ema", "macd", "adx", "donchian", "supertrend", "aroon"}
    assert all(c.category in {"trend", "momentum", "volatility", "volume"} for c in core)


@pytest.mark.parametrize("cls", LEGACY, ids=lambda c: c.id)
def test_warmup_contract_and_declared_outputs(cls: type) -> None:
    ind = cls()
    out = ind.run(BARS, CTX)
    assert list(out.columns) == cls.outputs and out.index.equals(BARS.index)
    w = ind.warmup()
    assert out.iloc[: w - 1].isna().all().all(), "outputs before warmup must be NaN"
    after = out.iloc[w - 1 :]
    assert np.isfinite(after.to_numpy()).all(), "outputs from warmup on must be finite"
    assert cls.reference and cls.causal and cls.pack in {"core", "pro", "underrated", "community"}


@pytest.mark.parametrize("cls", LEGACY, ids=lambda c: c.id)
def test_first_valid_value_sits_exactly_at_warmup(cls: type) -> None:
    out = cls().run(BARS, CTX)
    first = int(out.notna().all(axis=1).to_numpy().argmax())
    assert first == cls().warmup() - 1


def test_short_input_is_all_nan_not_an_error() -> None:
    out = run("sma", BARS.iloc[:5], n=20)
    assert out.isna().all().all()


def test_does_not_mutate_input() -> None:
    before = BARS.copy()
    for cls in LEGACY:
        cls().run(BARS, CTX)
    pd.testing.assert_frame_equal(BARS, before)


def test_bad_params_and_unknown_indicator() -> None:
    with pytest.raises(ValueError, match="fast"):
        get_indicator("macd", fast=30, slow=10)
    with pytest.raises(ValueError):
        get_indicator("sma", n=0)
    with pytest.raises(IndicatorError):
        get_indicator("nope")
    with pytest.raises(IndicatorError, match="lacks columns"):
        get_indicator("sma").run(BARS[["close"]])


def test_feature_store_computes_once_and_refuses_repainting() -> None:
    fs = FeatureStore(BARS)
    a, b = feature("sma", alias="fast", n=20), feature("sma", alias="again", n=20)
    frame = fs.frame([a, b])
    assert fs.computed == 1 and "fast.sma" in frame and "again.sma" in frame
    assert fs.frame([feature("sma", n=50)]).shape[1] == BARS.shape[1] + 1

    class Repaint(get_indicator("sma").__class__):  # type: ignore[misc]
        id = "repaint_test"
        causal = False

    register_indicator(Repaint)
    try:
        with pytest.raises(IndicatorError, match="repaints"):
            FeatureStore(BARS).get(feature("repaint_test", n=3))
    finally:
        base_registry().pop("repaint_test", None)  # keep the global registry clean for other tests
    with pytest.raises(IndicatorError, match="duplicate"):
        FeatureStore(BARS).frame([feature("sma", n=5), feature("sma", n=7)])
