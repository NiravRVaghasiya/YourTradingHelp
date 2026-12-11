"""Look-ahead test harness shared by every strategy (spec 11.2, G2)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from yourtradinghelp.strategies.base import Strategy, run_strategy

_NUM = re.compile(r"(?<![A-Za-z_.\d])[+-]?\d+(?:\.\d+)?")
RTOL = 1e-9


def rows_equal(a: pd.Series, b: pd.Series) -> None:
    """action and reason exact; confidence and numeric evidence within 1e-9 relative."""
    assert a["action"] == b["action"], (a["action"], b["action"])
    assert a["reason"] == b["reason"], (a["reason"], b["reason"])
    assert abs(a["confidence"] - b["confidence"]) <= RTOL * max(1.0, abs(b["confidence"]))
    assert a["evidence"].keys() == b["evidence"].keys()
    for k, v in a["evidence"].items():
        np.testing.assert_allclose(v, b["evidence"][k], rtol=RTOL, atol=1e-12)


def assert_prefix_invariant(
    strategy: Strategy, bars: pd.DataFrame, t: int, full: pd.DataFrame
) -> None:
    """strategy.generate(df[:t]).iloc[-1] == strategy.generate(df).loc[t]."""
    part = run_strategy(strategy, bars.iloc[:t])
    rows_equal(part.iloc[-1], full.iloc[t - 1])


def assert_shuffle_future_invariant(
    strategy: Strategy, bars: pd.DataFrame, t: int, seed: int, full: pd.DataFrame
) -> None:
    """Randomising every bar after t must not change any signal at or before t."""
    rng = np.random.default_rng(seed)
    d = bars.copy()
    cols = ["open", "high", "low", "close", "volume"]
    tail = d.iloc[t + 1 :][cols].to_numpy()
    d.iloc[t + 1 :, [d.columns.get_loc(c) for c in cols]] = tail[
        rng.permutation(len(tail))
    ] * rng.uniform(0.5, 2.0)
    out = run_strategy(strategy, d)
    for i in range(0, t + 1, max(1, t // 40)):  # sampled rows plus the last one below
        rows_equal(out.iloc[i], full.iloc[i])
    rows_equal(out.iloc[t], full.iloc[t])


def assert_start_offset_agrees(
    strategy: Strategy, bars: pd.DataFrame, offset: int, full: pd.DataFrame, extra: int = 250
) -> None:
    """Signals from two start offsets agree after warmup() + `extra` bars (state forgetting)."""
    shifted = run_strategy(strategy, bars.iloc[offset:])
    skip = strategy.warmup() + extra
    a, b = shifted.iloc[skip:], full.loc[shifted.index].iloc[skip:]
    assert len(a) > 50
    assert (a["action"] == b["action"]).all(), "state did not forget its starting point"


def numbers_in_reason_are_in_evidence(row: pd.Series) -> list[str]:
    """Return the numbers in `reason` that match no evidence value (to the printed precision)."""
    missing: list[str] = []
    for tok in _NUM.findall(row["reason"]):
        dec = len(tok.split(".")[1]) if "." in tok else 0
        tol = 0.5 * 10 ** (-dec) + 1e-9
        vals: list[Any] = list(row["evidence"].values())
        if not any(
            abs(float(tok) - v) <= tol or abs(abs(float(tok)) - abs(v)) <= tol for v in vals
        ):
            missing.append(tok)
    return missing
