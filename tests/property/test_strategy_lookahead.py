"""Prefix invariance, shuffle-future and start-offset tests for every registered strategy."""

from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.helpers import make_trend_bars
from tests.property.harness import (
    assert_prefix_invariant,
    assert_shuffle_future_invariant,
    assert_start_offset_agrees,
    numbers_in_reason_are_in_evidence,
)
from yourtradinghelp.strategies.base import run_strategy
from yourtradinghelp.strategies.registry import get_strategy, list_strategies

BARS = make_trend_bars().set_index("ts", drop=False)
KEYS = [
    c.id
    for c in list_strategies()
    if not c().is_trainable() and c.timeframe == "1d" and not c.needs_context
]  # day strategies: test_strategies_day.py  # trainable ones: test_lgbm.py
FULL = {k: run_strategy(get_strategy(k), BARS) for k in KEYS}
SETTINGS = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def test_week1_strategies_registered() -> None:
    assert {"sma_cross", "macd_cross", "donchian"} <= set(KEYS)


@pytest.mark.parametrize("key", KEYS)
@given(t=st.integers(min_value=1, max_value=len(BARS)))
@SETTINGS
def test_prefix_invariance(key: str, t: int) -> None:
    assert_prefix_invariant(get_strategy(key), BARS, t, FULL[key])


@pytest.mark.parametrize("key", KEYS)
@given(seed=st.integers(0, 10_000), t=st.integers(min_value=100, max_value=len(BARS) - 2))
@SETTINGS
def test_shuffle_future(key: str, seed: int, t: int) -> None:
    assert_shuffle_future_invariant(get_strategy(key), BARS, t, seed, FULL[key])


@pytest.mark.parametrize("key", KEYS)
@given(offset=st.integers(0, 150))
@settings(max_examples=8, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_state_start_offset(key: str, offset: int) -> None:
    assert_start_offset_agrees(get_strategy(key), BARS, offset, FULL[key])


@pytest.mark.parametrize("key", KEYS)
def test_output_contract(key: str) -> None:
    s, out = get_strategy(key), FULL[key]
    w = s.warmup()
    assert out["action"].isin(["BUY", "SELL", "HOLD"]).all()
    assert out["confidence"].between(0, 1).all()
    assert (out["action"].iloc[: w - 1] == "HOLD").all()
    assert (out["action"].iloc[w - 1 :] != "HOLD").all(), "state strategies never HOLD after warmup"
    assert out["action"].iloc[w - 1 :].nunique() == 2, "both BUY and SELL occur on trending data"


@pytest.mark.parametrize("key", KEYS)
def test_reason_numbers_are_in_evidence(key: str) -> None:
    out = FULL[key]
    bad = [
        (ts, numbers_in_reason_are_in_evidence(r))
        for ts, r in out.iloc[get_strategy(key).warmup() :].iterrows()
    ]
    assert not [b for b in bad if b[1]], bad[:3]
    assert all(r == "warming up" for r in out["reason"].iloc[: get_strategy(key).warmup() - 1])
