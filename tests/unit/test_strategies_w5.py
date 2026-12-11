"""Hand-checked behaviour of strategies 14-20 (spec 6.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.helpers import make_trend_bars
from yourtradinghelp.features.base import IndicatorContext
from yourtradinghelp.strategies.base import StrategyError, run_strategy
from yourtradinghelp.strategies.registry import get_strategy

TREND = make_trend_bars().set_index("ts", drop=False)


def frame(close: list[float], hl: float = 0.5, vol: float = 1000.0) -> pd.DataFrame:
    c = np.array(close, dtype=float)
    idx = pd.date_range("2020-01-01", periods=len(c), freq="B", tz="UTC")
    return pd.DataFrame(
        {"open": c, "high": c + hl, "low": c - hl, "close": c, "volume": vol}, index=idx
    )


def noisy(drift: float, n: int = 700, seed: int = 1) -> list[float]:
    r = np.random.default_rng(seed).normal(drift, 0.008, n)
    return list(100 * np.exp(np.cumsum(r)))


def test_keys_roundtrip() -> None:
    for key in (
        "ewmac@carver", "kama_er@10_2_30", "connors_rsi2@2_10_90", "fisher_reversal@10",
        "avwap_reclaim", "high52@0.95_0.75", "trend_template",
    ):  # fmt: skip
        assert get_strategy(key).key == key
    with pytest.raises(StrategyError):
        get_strategy("connors_rsi2@2_90_10")
    with pytest.raises(StrategyError):
        get_strategy("high52@0.5_0.9")


@pytest.mark.parametrize("key", ["ewmac@carver", "kama_er@10_2_30"])
def test_trend_followers_follow_a_steady_trend(key: str) -> None:
    s = get_strategy(key)
    up = run_strategy(s, frame(noisy(0.004)))
    down = run_strategy(s, frame(noisy(-0.004)))
    assert up["action"].iloc[-1] == "BUY" and down["action"].iloc[-1] == "SELL"
    assert up["confidence"].iloc[-1] > 0.1


def test_ewmac_forecast_is_capped_and_confidence_is_its_size() -> None:
    out = run_strategy(get_strategy("ewmac@carver"), frame(noisy(0.02)))
    fc = pd.Series([e.get("fc") for e in out["evidence"]], index=out.index).dropna()
    assert fc.max() <= 20.0 + 1e-9
    assert out["confidence"].iloc[-1] == pytest.approx(abs(fc.iloc[-1]) / 20.0)


def test_connors_rsi2_buys_a_dip_in_an_uptrend_and_exits_on_the_bounce() -> None:
    up = [100 + 0.5 * i for i in range(260)]
    dip = [up[-1] - 2.5 * k for k in range(1, 5)]
    bounce = [dip[-1] + 3 * k for k in range(1, 6)]
    out = run_strategy(get_strategy("connors_rsi2@2_10_90"), frame(up + dip + bounce))
    ev = pd.DataFrame(list(out["evidence"]), index=out.index)
    bought = out.index[(out["action"] == "BUY").to_numpy()]
    assert (
        len(bought) > 0
        and (ev.loc[bought[0], "rsi"] < 10)
        and (ev.loc[bought[0], "close"] > ev.loc[bought[0], "sma"])
    )
    assert out["action"].iloc[-1] == "SELL"  # the bounce took the close above SMA5


def test_fisher_reversal_enters_only_on_a_cross_back_above_minus_1_5() -> None:
    out = run_strategy(get_strategy("fisher_reversal@10"), TREND)
    f = pd.Series([e.get("f", np.nan) for e in out["evidence"]], index=out.index)
    flips = out.index[((out["action"] == "BUY") & (out["action"].shift(1) == "SELL")).to_numpy()]
    assert len(flips) > 0
    for t in flips:
        i = out.index.get_loc(t)
        assert f.iloc[i - 1] < -1.5 <= f.iloc[i]


def test_avwap_reclaim_needs_volume_and_a_cross() -> None:
    out = run_strategy(get_strategy("avwap_reclaim"), TREND)
    ev = pd.DataFrame(list(out["evidence"]), index=out.index)
    flips = out.index[((out["action"] == "BUY") & (out["action"].shift(1) == "SELL")).to_numpy()]
    assert len(flips) > 0
    assert (ev.loc[flips, "rvol"] > 1.5).all() and (
        ev.loc[flips, "close"] > ev.loc[flips, "near"]
    ).all()


def bench(n: int, drift: float = 0.0) -> IndicatorContext:
    """A benchmark (rs_sector) with its own drift; re-baselined in Week 8 from the RS proxies."""
    return IndicatorContext(calendar="xnys", symbol="X", benchmark=frame(noisy(drift, n, seed=9)))


def test_high52_buys_near_the_high_and_sells_far_below() -> None:
    s = get_strategy("high52@0.95_0.75")
    out = run_strategy(s, frame(noisy(0.004, 900)), bench(900))
    assert out["action"].iloc[-1] == "BUY" and out["confidence"].iloc[-1] > 0.95
    out2 = run_strategy(s, frame(noisy(-0.004, 900)), bench(900))
    assert out2["action"].iloc[-1] == "SELL"
    # the same stock lagging a stronger benchmark: near its high but the RS line falls, no buy
    lag = run_strategy(s, frame(noisy(0.004, 900)), bench(900, 0.012))
    assert (lag["action"].iloc[s.warmup() :] == "BUY").sum() == 0
    assert (run_strategy(s, frame(noisy(0.004, 900)))["action"] == "BUY").sum() == 0  # no benchmark


def test_trend_template_buys_only_when_all_seven_rules_pass() -> None:
    s = get_strategy("trend_template")
    out = run_strategy(s, frame(noisy(0.004, 900)), bench(900))
    ev = pd.DataFrame(list(out["evidence"]), index=out.index)
    ok = out.iloc[s.warmup() :]
    assert ((ok["action"] == "BUY") == (ev.loc[ok.index, "passed"] == 7)).all()
    assert (ok["action"] == "BUY").any()
    assert run_strategy(s, frame(noisy(-0.004, 900)), bench(900))["action"].iloc[-1] == "SELL"
    assert ok["confidence"].between(0, 1).all()
    assert (run_strategy(s, frame(noisy(0.004, 900)))["action"] == "BUY").sum() == 0  # no benchmark


@pytest.mark.parametrize("key", ["high52@0.95_0.75", "trend_template"])
def test_benchmark_strategies_are_causal_in_bars_and_benchmark(key: str) -> None:
    """19 and 20 read the benchmark since Week 8, so the generic harness (bare bars) skips them:
    a prefix of bars and benchmark gives the same rows, and shuffling the future changes none."""
    bars, ctx = frame(noisy(0.003, 900, seed=3)), bench(900, 0.001)
    full = run_strategy(get_strategy(key), bars, ctx)
    assert ctx.benchmark is not None
    for t in (500, 700, 899):
        part = run_strategy(
            get_strategy(key), bars.iloc[:t],
            IndicatorContext(calendar="xnys", symbol="X", benchmark=ctx.benchmark.iloc[:t]),
        )  # fmt: skip
        assert part["action"].iloc[-1] == full["action"].iloc[t - 1]
        assert part["confidence"].iloc[-1] == pytest.approx(full["confidence"].iloc[t - 1])
    t = 600
    rng = np.random.default_rng(5)
    shuf = bars.copy()
    shuf.iloc[t:] = bars.iloc[t:].to_numpy()[rng.permutation(len(bars) - t)]
    b2 = ctx.benchmark.copy()
    b2.iloc[t:] = ctx.benchmark.iloc[t:].to_numpy()[rng.permutation(len(bars) - t)]
    out = run_strategy(
        get_strategy(key), shuf, IndicatorContext(calendar="xnys", symbol="X", benchmark=b2)
    )
    assert (out["action"].iloc[:t] == full["action"].iloc[:t]).all()
