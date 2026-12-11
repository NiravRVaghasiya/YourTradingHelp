"""Strategies 21-24 on intraday bars (spec 6.3, 11.2): contract, look-ahead and session rules."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.property.harness import numbers_in_reason_are_in_evidence, rows_equal
from tests.unit.test_resample_htf import make
from yourtradinghelp.backtest.costs import get_cost_model
from yourtradinghelp.backtest.engine import BacktestParams, run_backtest
from yourtradinghelp.core import clock
from yourtradinghelp.core.config import CostsCfg, load_config
from yourtradinghelp.features.base import IndicatorContext
from yourtradinghelp.strategies.base import Strategy, StrategyError, run_strategy
from yourtradinghelp.strategies.registry import get_strategy

CFG = load_config(Path(__file__).resolve().parents[2] / "config" / "yourtradinghelp.yaml")
EQ = make("xnys", "5m", date(2022, 1, 3), date(2022, 4, 1), symbol="SPY")
FX = make("fx", "15m", date(2022, 1, 3), date(2022, 3, 31), symbol="EURUSD")
CASES = {
    "orb@15": (EQ, "xnys", "5m"),
    "vwap_revert@2sd": (EQ, "xnys", "5m"),
    "intraday_momentum": (EQ, "xnys", "5m"),
    "session_breakout": (FX, "fx", "15m"),
}
SET = settings(max_examples=8, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def ctx(cal: str, tf: str) -> IndicatorContext:
    return IndicatorContext(calendar=cal, sessions=CFG.sessions, timeframe=tf)


def run(key: str, bars: pd.DataFrame | None = None) -> pd.DataFrame:
    b, cal, tf = CASES[key]
    return run_strategy(get_strategy(key), b if bars is None else bars, ctx(cal, tf))


FULL = {k: run(k) for k in CASES}


@pytest.mark.parametrize("key", CASES)
def test_contract_and_both_states_occur(key: str) -> None:
    s, out = get_strategy(key), FULL[key]
    w = s.warmup()
    assert s.eod_flat and "day" in s.styles
    assert (
        out["action"].isin(["BUY", "SELL", "HOLD"]).all() and out["confidence"].between(0, 1).all()
    )
    assert (out["action"].iloc[: w - 1] == "HOLD").all()
    assert (out["action"].iloc[w - 1 :] != "HOLD").all()
    assert {"BUY", "SELL"} <= set(out["action"])
    bad = [(t, numbers_in_reason_are_in_evidence(r)) for t, r in out.iloc[w:].iterrows()]
    assert not [b for b in bad if b[1]], bad[:2]
    buys = out[out["action"] == "BUY"]
    assert (buys["confidence"] > 0).mean() > 0.9


@pytest.mark.parametrize("key", CASES)
@given(frac=st.floats(0.0, 1.0))
@SET
def test_prefix_invariance(key: str, frac: float) -> None:
    b, _, _ = CASES[key]
    t = max(2, int(frac * len(b)))
    part = run(key, b.iloc[:t])
    rows_equal(part.iloc[-1], FULL[key].iloc[t - 1])


@pytest.mark.parametrize("key", CASES)
@given(seed=st.integers(0, 1000), frac=st.floats(0.4, 0.95))
@SET
def test_shuffle_future(key: str, seed: int, frac: float) -> None:
    b, _, _ = CASES[key]
    t = int(frac * len(b))
    rng = np.random.default_rng(seed)
    d = b.copy()
    cols = ["open", "high", "low", "close", "volume"]
    tail = d.iloc[t + 1 :][cols].to_numpy()
    d.iloc[t + 1 :, [d.columns.get_loc(c) for c in cols]] = tail[rng.permutation(len(tail))] * 1.4
    out = run(key, d)
    for i in range(0, t + 1, max(1, t // 30)):
        rows_equal(out.iloc[i], FULL[key].iloc[i])
    rows_equal(out.iloc[t], FULL[key].iloc[t])


@pytest.mark.parametrize("key", CASES)
def test_state_forgets_its_start(key: str) -> None:
    b, cal, tf = CASES[key]
    s = get_strategy(key)
    off = 137  # starts mid-session
    shifted = run(key, b.iloc[off:])
    skip = s.warmup() + (2 * 96 if tf == "15m" else 2 * 78) + 100
    a, c = shifted.iloc[skip:], FULL[key].loc[shifted.index].iloc[skip:]
    assert len(a) > 500
    assert (a["action"] == c["action"]).all()


def _tc(key: str) -> pd.DataFrame:
    b, cal, tf = CASES[key]
    from yourtradinghelp.features.registry import get_indicator

    return get_indicator("time_context").run(b, ctx(cal, tf))


def test_orb_only_buys_after_the_opening_range_has_closed_and_resets_every_session() -> None:
    out, tc = FULL["orb@15"], _tc("orb@15")
    buys = out["action"] == "BUY"
    assert (tc["min_since_open"][buys] > 15).all()
    first_bars = (tc["min_since_open"] == 5) & (out["action"] != "HOLD")
    assert (
        first_bars.any() and (out["action"][first_bars] == "SELL").all()
    )  # every session starts flat


def test_vwap_revert_fades_only_below_the_lower_band_and_waits_for_the_initial_balance() -> None:
    out, tc = FULL["vwap_revert@2sd"], _tc("vwap_revert@2sd")
    buys = out["action"] == "BUY"
    assert (tc["min_since_open"][buys] >= 60).all()
    held = buys.astype(int).groupby((~buys).cumsum()).cumsum()
    assert held.max() <= 12  # 12-bar time stop
    assert get_strategy("vwap_revert@2sd").p.sigmas == 2.0
    with pytest.raises(StrategyError):
        get_strategy("vwap_revert@big")


def test_intraday_momentum_holds_only_the_last_half_hour() -> None:
    out, tc = FULL["intraday_momentum"], _tc("intraday_momentum")
    buys = out["action"] == "BUY"
    assert buys.any() and (tc["min_to_close"][buys] <= 30).all()
    assert (out["confidence"][buys] >= 0).all()


def test_session_breakout_buys_only_after_the_asian_range_is_complete() -> None:
    from yourtradinghelp.features.registry import get_indicator

    b, cal, tf = CASES["session_breakout"]
    hl = get_indicator("session_hl").run(b, ctx(cal, tf))
    buys = FULL["session_breakout"]["action"] == "BUY"
    assert buys.any() and (hl["asia_done"][buys] == 1.0).all()


def test_day_strategies_end_every_session_flat_in_a_backtest() -> None:
    for key in ("orb@15", "vwap_revert@2sd", "intraday_momentum"):
        sig = FULL[key]
        out = run_backtest(
            EQ, sig, get_cost_model("equity_intraday", CostsCfg()),
            BacktestParams(calendar="xnys", eod_flat=True, skip_open_bars=1), symbol="SPY", strategy_key=key,
        )  # fmt: skip
        fl = clock.session_flags("xnys", pd.DatetimeIndex(EQ.index), EQ["close_ts"])
        assert not out.in_position[fl["last"].to_numpy()].any()
        assert not out.open_position


def test_strategy_styles_and_markets_match_the_profiles() -> None:
    s: Strategy = get_strategy("intraday_momentum")
    assert s.asset_classes == {"etf_index"} and get_strategy("session_breakout").asset_classes == {
        "fx",
        "crypto",
    }
