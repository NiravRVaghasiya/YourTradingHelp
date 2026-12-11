"""Walk-forward splitter, fixed split and slice runs (spec 6.5, 11.2 fixed split, D12)."""

from __future__ import annotations

from datetime import date
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict

from tests.helpers import make_trend_bars
from yourtradinghelp.backtest.costs import EquityCosts
from yourtradinghelp.backtest.engine import BacktestParams
from yourtradinghelp.backtest.walkforward import (
    make_blocks,
    propose_split_date,
    run_walkforward,
    slice_metrics,
    split_index,
)
from yourtradinghelp.features.base import FeatureSpec
from yourtradinghelp.strategies.base import Strategy, build_output
from yourtradinghelp.strategies.registry import get_strategy

BARS = make_trend_bars(end=date(2021, 12, 31)).set_index("ts", drop=False)
COSTS = EquityCosts(10, 5)


def test_blocks_partition_the_tail_without_overlap_or_gap() -> None:
    bl = make_blocks(1000, min_train=504, test_block=21, purge=2)
    assert bl[0].test_start == 504 and bl[-1].test_end == 1000
    for a, b in zip(bl, bl[1:], strict=False):
        assert a.test_end == b.test_start
    for b in bl:
        assert b.train_start == 0 and b.train_end == b.test_start - 2  # purge gap, expanding window
        assert b.test_end - b.test_start <= 21


@given(
    n=st.integers(600, 2000),
    split=st.integers(520, 1900),
    block=st.integers(5, 40),
    purge=st.integers(0, 5),
)
@settings(max_examples=60, deadline=None)
def test_blocks_never_straddle_split_and_label_correctly(
    n: int, split: int, block: int, purge: int
) -> None:
    split = min(split, n - 1)
    bl = make_blocks(n, min_train=504, test_block=block, purge=purge, split_idx=split)
    for b in bl:
        assert not (b.test_start < split < b.test_end)
        assert b.label == ("validation" if b.test_end <= split else "oos")
        assert b.train_end <= b.test_start - purge and b.train_end >= 1


def test_rolling_window_and_bad_params() -> None:
    bl = make_blocks(800, min_train=300, test_block=50, rolling=200)
    assert all(b.train_end - b.train_start <= 200 for b in bl)
    with pytest.raises(ValueError):
        make_blocks(800, min_train=2, test_block=50, purge=5)
    with pytest.raises(ValueError):
        make_blocks(800, min_train=100, test_block=0)


def test_split_date_is_calendar_fixed_and_survives_appended_bars() -> None:
    short = BARS.iloc[:1500]
    d = propose_split_date(short.index, 0.6)
    assert d == short.index[900].date()
    # the stored date maps to the same bar however many bars are appended or dropped before it
    assert split_index(BARS.index, d) == 900
    assert split_index(BARS.index[100:], d) == 800
    with pytest.raises(ValueError):
        propose_split_date(short.index, 1.0)


def _run(key: str, bars: pd.DataFrame = BARS, split: date | None = None):  # type: ignore[no-untyped-def]
    return run_walkforward(
        bars, get_strategy(key), COSTS, BacktestParams(), symbol="X",
        min_train=504, test_block=21, split_date=split,
    )  # fmt: skip


def test_slices_cover_ranges_and_oos_starts_flat() -> None:
    split = propose_split_date(BARS.index, 0.6)
    r = _run("sma_cross@20_50", split=split)
    s = r.slices
    assert set(s) == {"full", "validation", "oos"}
    assert s["validation"].end == s["oos"].start == split_index(BARS.index, split)
    assert s["full"].start == 504 and s["full"].end == len(BARS)
    oos = s["oos"].output
    assert not oos.in_position[0] or oos.trades[0].entry_ts >= BARS.index[s["oos"].start]
    # the first OOS trade enters at or after the first OOS bar: nothing carried over from validation
    assert all(t.entry_ts >= BARS.index[s["oos"].start] for t in oos.trades)
    assert all(
        t.exit_ts is None or t.exit_ts <= BARS.index[s["validation"].end - 1]
        for t in s["validation"].output.trades
    )
    assert oos.equity["equity"].iloc[0] == pytest.approx(BacktestParams().initial_equity, rel=0.05)


def test_block_metrics_chain_to_the_slice_total() -> None:
    r = _run("macd_cross@12_26_9", split=propose_split_date(BARS.index, 0.6))
    sl = r.slices["full"]
    growth = np.prod([1 + m["total_return"] for m in sl.block_metrics])
    assert growth == pytest.approx(1 + sl.output.metrics["total_return"], rel=1e-9)
    whole = slice_metrics(sl.output, 0, len(sl.output.equity))
    assert whole["total_return"] == pytest.approx(sl.output.metrics["total_return"])


def test_no_split_means_one_full_slice() -> None:
    assert set(_run("sma_cross@20_50").slices) == {"full"}


def test_validation_choices_cannot_see_oos_bars() -> None:
    """Changing every bar from the split on leaves the validation slice identical."""
    split = propose_split_date(BARS.index, 0.6)
    k = split_index(BARS.index, split)
    changed = BARS.copy()
    cols = ["open", "high", "low", "close"]
    rng = np.random.default_rng(0)
    changed.iloc[k:, [changed.columns.get_loc(c) for c in cols]] *= rng.uniform(
        0.7, 1.4, (len(BARS) - k, 1)
    )
    a = _run("sma_cross@20_50", split=split).slices["validation"].output.equity["equity"].to_numpy()
    b = (
        _run("sma_cross@20_50", changed, split=split)
        .slices["validation"]
        .output.equity["equity"]
        .to_numpy()
    )
    # the last validation bar's decision fills on the first OOS open, so compare all but that one
    np.testing.assert_allclose(a[:-1], b[:-1], rtol=1e-9)


class _Probe(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProbeStrategy(Strategy):
    """Trainable test double: records what fit() saw and predicts from the training mean."""

    id = "probe"
    family = "ml"
    params_model = _Probe
    regime_affinity: ClassVar = {"TREND_UP": 1.0, "TREND_DOWN": 1.0, "RANGE": 1.0, "HIGH_VOL": 1.0}
    styles: ClassVar = {"swing"}
    asset_classes: ClassVar = {"equity"}
    purge = 3

    def __init__(self) -> None:
        super().__init__()
        self.fits: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        self.mean = 0.0

    def warmup(self) -> int:
        return 1

    def required_features(self) -> list[FeatureSpec]:
        return []

    def is_trainable(self) -> bool:
        return True

    def fit(self, df: pd.DataFrame) -> None:
        self.fits.append((df.index[0], df.index[-1]))
        self.mean = float(df["close"].mean())

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        act = np.where(df["close"].to_numpy() > self.mean, "BUY", "SELL")
        n = len(df)
        return build_output(
            df.index, act, np.full(n, 0.5), ["probe"] * n, [{} for _ in range(n)], 1
        )


def test_trainable_strategy_is_fitted_on_training_window_only() -> None:
    s = ProbeStrategy()
    r = run_walkforward(
        BARS, s, COSTS, BacktestParams(), symbol="X", min_train=504, test_block=21, split_date=None
    )
    assert len(s.fits) == len(r.blocks)
    for (fs, fe), b in zip(s.fits, r.blocks, strict=True):
        assert fs == BARS.index[b.train_start]
        assert fe == BARS.index[b.train_end - 1] and b.train_end == b.test_start - 3  # purge
        assert fe < BARS.index[b.test_start - 3]
    assert (r.signals["action"].iloc[: r.blocks[0].test_start] == "HOLD").all()
    assert (r.signals["action"].iloc[r.blocks[0].test_start :] != "HOLD").all()


def test_too_short_history_is_an_error() -> None:
    with pytest.raises(ValueError, match="too few"):
        run_walkforward(
            BARS.iloc[:400],
            get_strategy("sma_cross@20_50"),
            COSTS,
            BacktestParams(),
            symbol="X",
            min_train=504,
            test_block=21,
        )
