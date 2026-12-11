"""Packs K (forex), L (crypto) and M (commodities) on synthetic bars and fixture context."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.ctxhelpers import series, shuffle_tail
from tests.helpers import make_bars
from yourtradinghelp.features.base import IndicatorContext
from yourtradinghelp.features.registry import get_indicator, list_indicators

SET = settings(max_examples=5, deadline=None, suppress_health_check=[HealthCheck.too_slow])
START, END = date(2016, 1, 4), date(2022, 12, 30)
PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD", "EURGBP", "EURJPY"]


def _b(sym: str, cal: str, seed: int) -> pd.DataFrame:
    return make_bars(sym, START, END, seed=seed, calendar=cal).set_index("ts", drop=False)


FX = {s: _b(s, "fx", 40 + i) for i, s in enumerate(PAIRS)}
BARS = FX["EURUSD"]
N = len(BARS)


def _wk(n: int, start: str = "2016-01-05", freq: str = "7D") -> list[str]:
    return [str(t.date()) for t in pd.date_range(start, periods=n, freq=freq)]


def _rates(ccy: str, level: float) -> pd.DataFrame:
    months = [str(t.date()) for t in pd.date_range("2015-01-01", periods=96, freq="MS")]
    vals = [level + 0.05 * i % 3 + (0.02 * i if ccy == "USD" else 0.0) for i in range(96)]
    return series(
        months, vals, [str((pd.Timestamp(m) + pd.Timedelta(days=30)).date()) for m in months]
    )


FX_CTX = IndicatorContext(
    calendar="fx", symbol="EURUSD", pip_size=0.0001,
    universe={k: v for k, v in FX.items() if k != "EURUSD"},
    context={
        "RATE:EUR": _rates("EUR", 1.0), "RATE:USD": _rates("USD", 0.5),
        "COT_COMM": series(_wk(300), [float(i * 37 % 211 - 100) for i in range(300)],
                           [str((pd.Timestamp(d) + pd.Timedelta(days=4)).date()) for d in _wk(300)]),
        "COT_NONCOMM": series(_wk(300), [float(i * 53 % 197 - 90) for i in range(300)],
                              [str((pd.Timestamp(d) + pd.Timedelta(days=4)).date()) for d in _wk(300)]),
    },
)  # fmt: skip

CR = make_bars("BTC-USD", START, END, seed=5, calendar="crypto").set_index("ts", drop=False)
H8 = [str(t) for t in pd.date_range("2016-01-04", periods=3000, freq="8h")]
CR_CTX = IndicatorContext(
    calendar="crypto", symbol="BTC-USD",
    context={
        "FUNDING": series(H8, [0.0001 + 0.00005 * np.sin(i / 7) for i in range(3000)]),
        "OI": series(H8, [1e6 + 1e3 * i for i in range(3000)]),
        "FUT": series(H8, [100 + 0.001 * i for i in range(3000)]),
        "LSR": series(H8, [1.5] * 3000),
    },
)  # fmt: skip

GOLD = _b("GOLD", "xnys", 70)
CM_CTX = IndicatorContext(
    calendar="xnys", symbol="GOLD",
    universe={"SILVER": _b("SILVER", "xnys", 71), "COPPER": _b("COPPER", "xnys", 72)},
    context={
        "FRONT2": series([str(GOLD.index[1].date())], [GOLD["close"].iloc[0] * 1.02]),
        "EIA_CRUDE": series(
            _wk(400, "2015-01-02"), [400_000 + 1000.0 * (i % 52) + 50 * i for i in range(400)],
            [str((pd.Timestamp(d) + pd.Timedelta(days=5)).date()) for d in _wk(400, "2015-01-02")],
        ),
    },
)  # fmt: skip

CASES: list[tuple[str, pd.DataFrame, IndicatorContext]] = []
for pack, frame, ctx in (("fx", BARS, FX_CTX), ("crypto", CR, CR_CTX), ("commodity", GOLD, CM_CTX)):
    for cls in list_indicators(pack=pack):
        CASES.append((cls.id, frame, ctx))
FULL = {cid: get_indicator(cid).run(f, c) for cid, f, c in CASES}
IDS = [c[0] for c in CASES]


def test_three_packs_are_built() -> None:
    assert {"currency_strength", "carry", "dollar_index", "cot", "round_levels"} <= set(IDS)
    assert {"funding", "open_interest", "basis", "long_short_ratio", "weekend_vol"} <= set(IDS)
    assert {"term_structure", "eia_inventory", "metal_ratios"} <= set(IDS)
    assert all(get_indicator(i).causal for i in IDS)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_outputs_and_no_infinities(case: tuple) -> None:  # type: ignore[type-arg]
    cid, frame, _ = case
    out = FULL[cid]
    assert list(out.columns) == get_indicator(cid).outputs and out.index.equals(frame.index)
    assert not np.isinf(out.to_numpy()).any() and out.notna().any().any()


@pytest.mark.parametrize("case", CASES, ids=IDS)
@given(data=st.data())
@SET
def test_prefix_invariance(case: tuple, data: st.DataObject) -> None:  # type: ignore[type-arg]
    cid, frame, ctx = case
    t = data.draw(st.integers(min_value=1, max_value=len(frame)))
    part = get_indicator(cid).run(frame.iloc[:t], ctx)
    np.testing.assert_allclose(
        part.iloc[-1].to_numpy(), FULL[cid].iloc[t - 1].to_numpy(), rtol=1e-9, atol=1e-12,
        equal_nan=True,
    )  # fmt: skip


@pytest.mark.parametrize("case", CASES, ids=IDS)
@given(data=st.data())
@SET
def test_shuffle_future(case: tuple, data: st.DataObject) -> None:  # type: ignore[type-arg]
    cid, frame, ctx = case
    t = data.draw(st.integers(min_value=300, max_value=len(frame) - 2))
    seed = data.draw(st.integers(0, 1000))
    c2 = IndicatorContext(
        calendar=ctx.calendar, symbol=ctx.symbol, pip_size=ctx.pip_size, context=ctx.context,
        universe={k: shuffle_tail(v, t, seed) for k, v in ctx.universe.items()},
    )  # fmt: skip
    a = get_indicator(cid).run(shuffle_tail(frame, t, seed), c2).iloc[: t + 1].to_numpy()
    np.testing.assert_allclose(
        a, FULL[cid].iloc[: t + 1].to_numpy(), rtol=1e-9, atol=1e-12, equal_nan=True
    )


def test_currency_strength_signs_and_pair_count() -> None:
    out = FULL["currency_strength"]
    assert out["n_pairs"].iloc[-1] == 9 and out["diff"].iloc[-1] == pytest.approx(
        out["base"].iloc[-1] - out["quote"].iloc[-1]
    )
    lr = {s: np.log(f["close"]).diff(20) for s, f in FX.items()}
    eur = np.mean([lr["EURUSD"].iloc[-1], lr["EURGBP"].iloc[-1], lr["EURJPY"].iloc[-1]])
    assert out["base"].iloc[-1] == pytest.approx(eur)
    usd = np.mean([-lr["EURUSD"].iloc[-1], -lr["GBPUSD"].iloc[-1], lr["USDJPY"].iloc[-1],
                   -lr["AUDUSD"].iloc[-1], lr["USDCAD"].iloc[-1], lr["USDCHF"].iloc[-1],
                   -lr["NZDUSD"].iloc[-1]])  # fmt: skip
    assert out["quote"].iloc[-1] == pytest.approx(usd)
    lone = get_indicator("currency_strength").run(BARS, IndicatorContext(calendar="fx"))
    assert lone.isna().all().all()  # unknown symbol: NaN


def test_carry_is_the_rate_difference_visible_at_each_bar() -> None:
    out = FULL["carry"]
    ts = BARS["close_ts"]
    i = int(ts.searchsorted(pd.Timestamp("2018-06-15", tz="UTC")))
    eur, usd = FX_CTX.context["RATE:EUR"], FX_CTX.context["RATE:USD"]
    cut = ts.iloc[i]
    b = eur[pd.to_datetime(eur["available_from"], utc=True) <= cut].iloc[-1]["value"]
    q = usd[pd.to_datetime(usd["available_from"], utc=True) <= cut].iloc[-1]["value"]
    assert out["diff"].iloc[i] == pytest.approx(b - q)
    assert 0.0 <= out["pct"].dropna().min() and out["pct"].max() <= 1.0
    assert (
        get_indicator("carry")
        .run(BARS, IndicatorContext(calendar="fx", symbol="EURUSD"))
        .isna()
        .all()
        .all()
    )


def test_dollar_index_proxy_and_correlation() -> None:
    out = FULL["dollar_index"]
    i = 500  # synthetic prices are near 100, so only the formula is checked, not the level
    w = {"EURUSD": -0.576, "GBPUSD": -0.119, "USDJPY": 0.136, "USDCAD": 0.091, "USDCHF": 0.036}
    num = sum(k * np.log(FX[s]["close"].iloc[i]) for s, k in w.items())
    assert out["usd_index"].iloc[i] == pytest.approx(
        50.14348112 * np.exp(num / sum(abs(k) for k in w.values()))
    )
    assert out["corr"].dropna().between(-1.0001, 1.0001).all()


def test_cot_is_used_from_the_saturday_after_the_tuesday_report() -> None:
    out = FULL["cot"]
    first_avail = pd.Timestamp("2016-01-09", tz="UTC")  # report of Tue 5 Jan 2016
    before = BARS["close_ts"] < first_avail
    assert out["comm_net"][before].isna().all()
    after = out["comm_net"][~before]
    assert after.iloc[0] == 0 * 37 % 211 - 100  # the first report's net
    assert out["comm_pct"].dropna().between(0, 1).all()


def test_round_levels_distance() -> None:
    out = FULL["round_levels"]
    c = BARS["close"].iloc[100]
    step = 0.005
    assert out["dist_pips"].iloc[100] == pytest.approx((c - round(c / step) * step) / 0.0001)
    assert set(out["at_level"].dropna().unique()) <= {0.0, 1.0}
    yen = IndicatorContext(calendar="fx", symbol="USDJPY")
    j = get_indicator("round_levels").run(FX["USDJPY"], yen)  # JPY pip is 0.01
    c2 = FX["USDJPY"]["close"].iloc[100]
    assert j["dist_pips"].iloc[100] == pytest.approx((c2 - round(c2 / 0.5) * 0.5) / 0.01)


def test_funding_basis_open_interest_and_ratio() -> None:
    f = FULL["funding"]
    i = 2999 // 3  # a bar well inside the series
    assert f["pct90"].dropna().between(0, 1).all() and f["rate"].notna().any()
    oi = FULL["open_interest"]
    assert (oi["oi_chg"].dropna() > 0).all()  # open interest only rises in the fixture
    b = FULL["basis"]["basis_pct"].dropna()
    assert len(b) > 0
    assert FULL["long_short_ratio"]["ratio"].dropna().eq(1.5).all()
    assert i > 0


def test_funding_waits_for_available_from() -> None:
    s = series(["2020-03-01T00:00:00Z"], [0.003], ["2020-03-01T08:00:00Z"])
    out = get_indicator("funding").run(
        CR, IndicatorContext(calendar="crypto", context={"FUNDING": s})
    )
    ct = CR["close_ts"]
    assert out["rate"][ct < pd.Timestamp("2020-03-01T08:00:00Z")].isna().all()
    assert out["rate"][ct >= pd.Timestamp("2020-03-02T00:00:00Z")].eq(0.003).all()


def test_weekend_vs_weekday_volatility() -> None:
    out = FULL["weekend_vol"]
    assert (out["weekday"].dropna() > 0).all() and out["ratio"].dropna().gt(0).all()


def test_term_structure_roll_yield_and_contango() -> None:
    out = FULL["term_structure"]
    f1 = GOLD["close"].iloc[200]
    f2 = GOLD["close"].iloc[0] * 1.02
    assert out["roll_yield"].iloc[200] == pytest.approx((f1 / f2 - 1) * 12)
    assert out["contango"].iloc[200] == float(f2 > f1)
    assert out["roll_yield"].iloc[0] != out["roll_yield"].iloc[0]  # NaN before the series exists


def test_eia_surprise_uses_the_same_week_of_previous_years() -> None:
    out = FULL["eia_inventory"]
    s = CM_CTX.context["EIA_CRUDE"]
    ts = pd.to_datetime(s["ts"]).dt.tz_localize(None)
    i = 300
    ref = []
    for y in range(1, 6):
        t0 = ts.iloc[i] - pd.DateOffset(years=y)
        m = (ts >= t0 - pd.Timedelta(days=3)) & (ts <= t0 + pd.Timedelta(days=3))
        if m.any():
            ref.append(float(s["value"][m].iloc[0]))
    assert len(ref) >= 3
    avail = pd.Timestamp(s["available_from"].iloc[i])
    j = int(GOLD["close_ts"].searchsorted(avail)) + 1  # a bar after the report, before the next
    assert out["vs_5y"].iloc[j] == pytest.approx(s["value"].iloc[i] - np.mean(ref))
    assert out["inventory"].iloc[j] == s["value"].iloc[i]
    assert (
        out["inventory"][GOLD["close_ts"] < pd.Timestamp(s["available_from"].iloc[0])].isna().all()
    )


def test_metal_ratios_and_missing_symbols() -> None:
    out = FULL["metal_ratios"]
    s = CM_CTX.universe["SILVER"]["close"].reindex(GOLD.index).ffill(limit=3)
    c = CM_CTX.universe["COPPER"]["close"].reindex(GOLD.index).ffill(limit=3)
    assert out["gold_silver"].iloc[400] == pytest.approx(GOLD["close"].iloc[400] / s.iloc[400])
    assert out["copper_gold"].iloc[400] == pytest.approx(c.iloc[400] / GOLD["close"].iloc[400])
    part = get_indicator("metal_ratios").run(GOLD, IndicatorContext(symbol="GOLD"))
    assert part.isna().all().all()
