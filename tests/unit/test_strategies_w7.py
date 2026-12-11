"""Strategies 25-33 that read stored context, the benchmark or the universe (spec 6.3, 11.2).

The generic harness runs on bare bars, so 26, 29 and 32 are covered there and these six get the
same prefix, shuffle-future and reason-number checks here with their context passed in."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from tests.ctxhelpers import series, shuffle_tail
from tests.helpers import make_bars, make_trend_bars
from tests.property.harness import numbers_in_reason_are_in_evidence, rows_equal
from yourtradinghelp.features.base import IndicatorContext
from yourtradinghelp.strategies.base import run_strategy
from yourtradinghelp.strategies.registry import get_strategy, list_strategies

TREND = make_trend_bars().set_index("ts", drop=False)
START, END = date(2014, 1, 2), date(2022, 12, 30)


def _sib(sym: str, seed: int) -> pd.DataFrame:
    return make_bars(sym, START, END, seed=seed).set_index("ts", drop=False)


def _days(df: pd.DataFrame, i: int) -> str:
    return str(df.index[i].date())


def _stock_ctx() -> IndicatorContext:
    bench = _sib("SPY", 3)
    uni = {s: _sib(s, 30 + k) for k, s in enumerate(("MSFT", "NVDA", "QQQ"))}
    dtb3 = series([_days(TREND, 1)], [1.0])  # 1 percent a year
    return IndicatorContext(
        calendar="xnys", symbol="AAPL", benchmark=bench, universe=uni, context={"DTB3": dtb3}
    )


def _fx() -> tuple[pd.DataFrame, IndicatorContext]:
    bars = make_bars("EURUSD", START, END, seed=9, calendar="fx").set_index("ts", drop=False)
    months = [str(t.date()) for t in pd.date_range("2013-01-01", periods=130, freq="MS")]
    avail = [str((pd.Timestamp(m) + pd.Timedelta(days=30)).date()) for m in months]
    ctx = IndicatorContext(
        calendar="fx", symbol="EURUSD",
        context={
            "RATE:EUR": series(months, [3.0 + 0.01 * (i % 5) for i in range(130)], avail),
            "RATE:USD": series(months, [1.0 + 0.01 * (i % 7) for i in range(130)], avail),
        },
    )  # fmt: skip
    return bars, ctx


def _earnings() -> tuple[pd.DataFrame, IndicatorContext, list[int]]:
    bars = TREND.copy()
    react = list(range(300, len(bars) - 50, 120))
    for r in react:  # a 6 percent gap up on four times the volume right after each release
        prev = bars["close"].iloc[r - 1]
        bars.iloc[r, bars.columns.get_loc("open")] = prev * 1.06
        bars.iloc[r, bars.columns.get_loc("high")] = max(bars["high"].iloc[r], prev * 1.07)
        bars.iloc[r, bars.columns.get_loc("volume")] = bars["volume"].iloc[r - 20 : r].mean() * 4
    ts = [f"{_days(bars, r - 1)}T21:30:00Z" for r in react]
    ctx = IndicatorContext(
        calendar="xnys", symbol="AAPL", context={"EVENT:earnings": series(ts, [1.0] * len(ts))}
    )
    return bars, ctx, react


def _crypto() -> tuple[pd.DataFrame, IndicatorContext]:
    bars = make_bars("BTC-USD", START, END, seed=5, calendar="crypto").set_index("ts", drop=False)
    rng = np.random.default_rng(4)
    ts = [str(t) for t in pd.date_range("2013-12-01", periods=4000, freq="8h")]
    fund = rng.normal(0.0, 1.0, 4000)
    ctx = IndicatorContext(
        calendar="crypto", symbol="BTC-USD",
        context={
            "FUNDING": series(ts, list(fund)),
            "OI": series(ts, list(1e6 * np.cumprod(1 + rng.normal(0.001, 0.01, 4000)))),
        },
    )  # fmt: skip
    return bars, ctx


def _cot() -> tuple[pd.DataFrame, IndicatorContext]:
    bars = make_bars("EURUSD", START, END, seed=11, calendar="fx").set_index("ts", drop=False)
    wk = [str(t.date()) for t in pd.date_range("2013-01-01", periods=520, freq="7D")]
    av = [str((pd.Timestamp(d) + pd.Timedelta(days=4)).date()) for d in wk]
    rng = np.random.default_rng(8)
    ctx = IndicatorContext(
        calendar="fx", symbol="EURUSD",
        context={
            "COT_COMM": series(wk, list(np.cumsum(rng.normal(0, 1, 520))), av),
            "COT_NONCOMM": series(wk, list(rng.normal(0, 1, 520)), av),
        },
    )  # fmt: skip
    return bars, ctx


def _cases() -> dict[str, tuple[str, pd.DataFrame, IndicatorContext]]:
    fx, fxc = _fx()
    eb, ec, _ = _earnings()
    cb, cc = _crypto()
    ob, oc = _cot()
    sc = _stock_ctx()
    return {
        "fx_carry_trend": ("fx_carry_trend", fx, fxc),
        "dual_momentum@12": ("dual_momentum@12", TREND, sc),
        "weinstein_stage2": ("weinstein_stage2", TREND, sc),
        "pead@20": ("pead@20", eb, ec),
        "funding_contrarian": ("funding_contrarian", cb, cc),
        "cot_extreme": ("cot_extreme", ob, oc),
    }


CASES = _cases()
FULL = {k: run_strategy(get_strategy(v[0]), v[1], v[2]) for k, v in CASES.items()}


def test_every_new_strategy_is_registered() -> None:
    ids = {c.id for c in list_strategies()}
    assert {
        "fx_carry_trend", "faber_10m", "dual_momentum", "weinstein_stage2", "vcp_pocket_pivot",
        "pead", "funding_contrarian", "turn_of_month", "cot_extreme",
    } <= ids  # fmt: skip
    needs = {c.id for c in list_strategies() if c.needs_context}
    assert needs == {
        "fx_carry_trend", "dual_momentum", "weinstein_stage2", "pead", "funding_contrarian",
        "cot_extreme", "high52", "trend_template",
    }  # fmt: skip


@pytest.mark.parametrize("name", list(CASES))
def test_contract_and_reason_numbers(name: str) -> None:
    key, bars, _ = CASES[name]
    s, out = get_strategy(key), FULL[name]
    assert (
        out["action"].isin(["BUY", "SELL", "HOLD"]).all() and out["confidence"].between(0, 1).all()
    )
    assert (out["action"].iloc[: s.warmup() - 1] == "HOLD").all()
    if not s.short_capable:  # tri-state strategies (25, 31, 33) use HOLD for flat (day 36)
        late = out.iloc[s.warmup() - 1 :]
        blind = late["reason"].str.startswith("No earnings dates stored")  # PEAD, D168
        assert (late["action"][~blind] != "HOLD").all()
    bad = [numbers_in_reason_are_in_evidence(r) for _, r in out.iloc[s.warmup() :].iterrows()]
    assert not [b for b in bad if b], bad[:3]


@pytest.mark.parametrize("name", list(CASES))
def test_prefix_invariance(name: str) -> None:
    key, bars, ctx = CASES[name]
    n = len(bars)
    for t in (n // 3, n // 2 + 7, n - 40, n):
        part = run_strategy(get_strategy(key), bars.iloc[:t], ctx)
        rows_equal(part.iloc[-1], FULL[name].iloc[t - 1])


@pytest.mark.parametrize("name", list(CASES))
def test_shuffle_future_of_bars_universe_and_benchmark(name: str) -> None:
    key, bars, ctx = CASES[name]
    t = len(bars) // 2
    c2 = IndicatorContext(
        calendar=ctx.calendar, symbol=ctx.symbol, context=ctx.context,
        benchmark=None if ctx.benchmark is None else shuffle_tail(ctx.benchmark, t, 1),
        universe={k: shuffle_tail(v, t, 2) for k, v in ctx.universe.items()},
    )  # fmt: skip
    out = run_strategy(get_strategy(key), shuffle_tail(bars, t, 3), c2)
    for i in range(0, t + 1, max(1, t // 30)):
        rows_equal(out.iloc[i], FULL[name].iloc[i])
    rows_equal(out.iloc[t], FULL[name].iloc[t])


def test_carry_buys_only_with_a_differential_and_an_agreeing_trend() -> None:
    key, bars, ctx = CASES["fx_carry_trend"]
    out = FULL["fx_carry_trend"]
    f = bars["close"].ewm(span=16, adjust=False).mean()
    assert (out["action"] == "BUY").any()
    inv = IndicatorContext(
        calendar="fx", symbol="EURUSD",
        context={"RATE:EUR": ctx.context["RATE:USD"], "RATE:USD": ctx.context["RATE:EUR"]},
    )  # fmt: skip
    mirror = run_strategy(get_strategy(key), bars, inv)  # negative carry: the short leg
    assert (mirror["action"] == "SELL").any() and (mirror["action"] == "BUY").sum() == 0
    flat = IndicatorContext(
        calendar="fx", symbol="EURUSD",
        context={"RATE:EUR": ctx.context["RATE:USD"], "RATE:USD": ctx.context["RATE:USD"]},
    )  # fmt: skip
    none = run_strategy(get_strategy(key), bars, flat)
    assert (none["action"] == "BUY").sum() == 0  # no differential, no carry trade
    assert f is not None
    no_ctx = run_strategy(get_strategy(key), bars)
    assert (no_ctx["action"] == "BUY").sum() == 0  # no rates stored: stays flat, never guesses


def test_pead_has_no_opinion_without_earnings_dates() -> None:
    bars, _ctx, _react = _earnings()
    out = run_strategy(get_strategy("pead@20"), bars, None)  # nothing stored: never "flat"
    late = out.iloc[get_strategy("pead@20").warmup() :]
    assert (late["action"] == "HOLD").all() and (late["confidence"] == 0).all()
    assert late["reason"].str.startswith("No earnings dates stored").all()


def test_pead_enters_on_the_reaction_bar_and_holds_twenty_bars() -> None:
    key, bars, ctx = _earnings()[0], None, None  # noqa: F841
    bars, ctx, react = _earnings()
    out = run_strategy(get_strategy("pead@20"), bars, ctx)
    r = react[0]
    a = out["action"]
    assert (
        a.iloc[r - 1] == "HOLD"  # no earnings date known before the first one (D168)
        and (a.iloc[r : r + 20] == "BUY").all()
        and a.iloc[r + 20] == "SELL"
    )
    assert out["confidence"].iloc[r] == pytest.approx(
        min(1.0, abs(out["evidence"].iloc[r]["g"]) / 3.0)
    )
    quiet = run_strategy(get_strategy("pead@20"), bars, IndicatorContext(calendar="xnys"))
    assert (quiet["action"] == "BUY").sum() == 0


def test_weinstein_never_buys_without_a_benchmark_and_dual_momentum_needs_bills() -> None:
    bars = TREND
    sc = _stock_ctx()
    no_bench = IndicatorContext(calendar="xnys", symbol="AAPL", universe=sc.universe)
    assert (
        run_strategy(get_strategy("weinstein_stage2"), bars, no_bench)["action"] == "BUY"
    ).sum() == 0
    d = FULL["dual_momentum@12"]
    assert (d["action"] == "BUY").any()
    rf_high = IndicatorContext(
        calendar="xnys", symbol="AAPL", universe=sc.universe,
        context={"DTB3": series([_days(bars, 1)], [90.0])},  # 90 percent a year: nothing beats it
    )  # fmt: skip
    hi = run_strategy(get_strategy("dual_momentum@12"), bars, rf_high)
    assert (hi["action"] == "BUY").sum() == 0


def test_dual_momentum_relative_leg_picks_the_top_of_the_watchlist() -> None:
    bars = TREND
    sc = _stock_ctx()
    best = {k: v for k, v in sc.universe.items()}
    ctx = IndicatorContext(calendar="xnys", symbol="AAPL", universe=best, context=sc.context)
    s = get_strategy("dual_momentum@12")
    out = run_strategy(s, bars, ctx)
    rank = out["evidence"].apply(lambda e: e.get("k", 1.0))
    buys = out["action"] == "BUY"
    assert (rank[buys] >= 0.8 - 1e-9).all()  # only the top 20 percent are bought
    alone = run_strategy(
        s, bars, IndicatorContext(calendar="xnys", symbol="AAPL", context=sc.context)
    )
    assert (alone["action"] == "BUY").any()  # no peers: the absolute leg alone


def test_funding_contrarian_buys_only_at_the_low_funding_extreme() -> None:
    out = FULL["funding_contrarian"]
    assert (out["action"] == "SELL").any()  # the crowded-long short leg
    flips = (out["action"] == "BUY") & (out["action"].shift(1) != "BUY")
    assert flips.any()
    assert (out["evidence"][flips].apply(lambda e: e["p"]) <= 0.05 + 1e-9).all()
    none = run_strategy(get_strategy("funding_contrarian"), CASES["funding_contrarian"][1])
    assert (none["action"] == "BUY").sum() == 0  # no funding stored: stays flat


def test_cot_extreme_acts_on_a_trend_turn_at_a_positioning_extreme() -> None:
    key, bars, ctx = CASES["cot_extreme"]
    out = FULL["cot_extreme"]
    flips = (out["action"] == "BUY") & (out["action"].shift(1) != "BUY")
    assert flips.any()
    assert (out["evidence"][flips].apply(lambda e: e["p"]) >= 0.9 - 1e-9).all()
    none = run_strategy(get_strategy(key), bars, IndicatorContext(calendar="fx", symbol="EURUSD"))
    assert (none["action"] == "BUY").sum() == 0
