"""Indicator causality (spec 11.2): value at row t from a prefix equals the full-series value."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.helpers import make_bars
from yourtradinghelp.features.base import IndicatorContext
from yourtradinghelp.features.registry import list_indicators

BARS = make_bars(end=pd.Timestamp("2021-12-31").date()).set_index("ts", drop=False)
CTX = IndicatorContext(
    benchmark=make_bars(seed=99, end=pd.Timestamp("2021-12-31").date()).set_index("ts", drop=False)
)
LEGACY_PACKS = {
    "core",
    "pro",
    "underrated",
    "community",
}  # later packs: test_pack_g.py, test_pack_hi.py
CAUSAL = [c for c in list_indicators() if c.causal and c.pack in LEGACY_PACKS]
FULL = {c.id: c().run(BARS, CTX) for c in CAUSAL}
SETTINGS = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@pytest.mark.parametrize("cls", CAUSAL, ids=lambda c: c.id)
@given(t=st.integers(min_value=1, max_value=len(BARS)))
@SETTINGS
def test_prefix_invariance(cls: type, t: int) -> None:
    """compute(df[:t]).iloc[-1] == compute(df).iloc[t-1] for every causal indicator."""
    part = cls().run(BARS.iloc[:t], CTX)
    np.testing.assert_allclose(
        part.iloc[-1].to_numpy(),
        FULL[cls.id].iloc[t - 1].to_numpy(),
        rtol=1e-9,
        atol=1e-12,
        equal_nan=True,
    )


@pytest.mark.parametrize("cls", CAUSAL, ids=lambda c: c.id)
@given(seed=st.integers(0, 10_000), t=st.integers(min_value=60, max_value=len(BARS) - 2))
@SETTINGS
def test_shuffle_future_does_not_change_past(cls: type, seed: int, t: int) -> None:
    """Randomising every bar after t must not change any value at or before t."""
    rng = np.random.default_rng(seed)
    d = BARS.copy()
    tail = d.iloc[t + 1 :].copy()
    perm = rng.permutation(len(tail))
    cols = ["open", "high", "low", "close", "volume"]
    tail[cols] = tail[cols].to_numpy()[perm] * rng.uniform(0.5, 2.0)
    d.iloc[t + 1 :] = tail
    a = cls().run(d, CTX).iloc[: t + 1]
    b = FULL[cls.id].iloc[: t + 1]
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1e-9, atol=1e-12, equal_nan=True)
