"""Walk-forward splitter, fixed validation / out-of-sample split and slice runner (spec 6.5, D12).

* Test blocks of `test_block` bars start after `min_train_bars`; the training window is
  expanding (or rolling N bars) and ends `purge + embargo` bars before the block starts.
* The calendar `split_date` is stored once per (profile, symbol, family) and never moves.
  Blocks never straddle it: a block is cut at the split. Blocks before it are `validation`
  (in-sample for tuning), blocks from it on are `oos`.
* Slices are separate engine runs: `validation` covers [first test bar, split), `oos` starts
  FLAT at the first bar on or after the split date, so nothing a validation position did
  carries into the out-of-sample figures. Within a slice the engine state (position, stop
  lockout) is carried across blocks, because signals are causal and an engine run over the
  slice is identical to running its blocks one after another with the state handed over.
* Trainable strategies (`is_trainable()`) are fitted per block on the training window only and
  predict only the block, so a block never sees its own labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from yourtradinghelp.backtest.costs import CostModel as EquityCosts
from yourtradinghelp.backtest.engine import BacktestOutput, BacktestParams, run_backtest
from yourtradinghelp.backtest.metrics import compute_metrics
from yourtradinghelp.features.base import IndicatorContext
from yourtradinghelp.features.pipeline import FeatureStore
from yourtradinghelp.strategies.base import Strategy, check_output


@dataclass(frozen=True)
class Block:
    train_start: int
    train_end: int  # exclusive; already reduced by purge + embargo
    test_start: int
    test_end: int  # exclusive
    label: str  # validation | oos | full


def split_index(index: pd.DatetimeIndex, split_date: date) -> int:
    """Position of the first bar whose UTC date is on or after `split_date`."""
    days = pd.DatetimeIndex(index).tz_convert("UTC").tz_localize(None).normalize()
    return int(days.searchsorted(pd.Timestamp(split_date), side="left"))


def propose_split_date(index: pd.DatetimeIndex, fraction: float) -> date:
    """Calendar date at `fraction` of the available history (stored once by the caller)."""
    if not 0 < fraction < 1:
        raise ValueError("fraction must be in (0, 1)")
    return pd.Timestamp(index[int(len(index) * fraction)]).date()


def make_blocks(
    n: int,
    *,
    min_train: int,
    test_block: int,
    purge: int = 0,
    embargo: int = 0,
    rolling: int | None = None,
    split_idx: int | None = None,
) -> list[Block]:
    if min_train < 1 or test_block < 1 or purge < 0 or embargo < 0:
        raise ValueError("bad walk-forward parameters")
    blocks: list[Block] = []
    start = min_train
    while start < n:
        end = min(start + test_block, n)
        if split_idx is not None and start < split_idx < end:
            end = split_idx  # never straddle the split
        t_end = start - purge - embargo
        if t_end < 1:
            raise ValueError("min_train must exceed purge + embargo")
        t_start = 0 if rolling is None else max(0, t_end - rolling)
        if split_idx is None:
            label = "full"
        else:
            label = "validation" if end <= split_idx else "oos"
        blocks.append(Block(t_start, t_end, start, end, label))
        start = end
    return blocks


def make_blocks_by_day(
    session_dates: np.ndarray,
    *,
    min_train_days: int,
    test_block_days: int,
    purge: int = 0,
    embargo: int = 0,
    rolling: int | None = None,
    split_idx: int | None = None,
) -> list[Block]:
    """Blocks for intraday bars with `min_train` and `test_block` counted in session days (spec
    6.5): a block starts on the first bar of a session and holds `test_block_days` sessions.
    `purge`, `embargo` and `rolling` stay in bars (they are label horizons)."""
    if min_train_days < 1 or test_block_days < 1 or purge < 0 or embargo < 0:
        raise ValueError("bad walk-forward parameters")
    n = len(session_dates)
    firsts = np.flatnonzero(np.concatenate([[True], session_dates[1:] != session_dates[:-1]]))
    blocks: list[Block] = []
    d = min_train_days
    while d < len(firsts):
        start = int(firsts[d])
        end = int(firsts[d + test_block_days]) if d + test_block_days < len(firsts) else n
        if split_idx is not None and start < split_idx < end:
            end = split_idx  # never straddle the split
        t_end = start - purge - embargo
        if t_end < 1:
            raise ValueError("min_train must exceed purge + embargo")
        t_start = 0 if rolling is None else max(0, t_end - rolling)
        label = "full" if split_idx is None else ("validation" if end <= split_idx else "oos")
        blocks.append(Block(t_start, t_end, start, end, label))
        d = int(np.searchsorted(firsts, end, side="left"))  # `split_idx` is a session start
    return blocks


def block_signals(
    strategy: Strategy,
    bars: pd.DataFrame,
    blocks: list[Block],
    ctx: IndicatorContext | None = None,
) -> pd.DataFrame:
    """Signals for every bar from the first test block on (earlier rows are HOLD).

    Non-trainable strategies are causal, so one pass over the full history gives exactly what a
    block-by-block run would. Trainable ones are fitted per block on the training window only.
    """
    frame = FeatureStore(bars, ctx).frame(strategy.required_features())
    if not strategy.is_trainable():
        out = strategy.generate(frame)
        check_output(strategy, frame, out)
        return out
    pieces: list[pd.DataFrame] = []
    for b in blocks:
        strategy.fit(frame.iloc[b.train_start : b.train_end])
        part = strategy.generate(frame.iloc[: b.test_end])  # only rows <= the block's last bar
        pieces.append(part.iloc[b.test_start : b.test_end])
    first = blocks[0].test_start
    head = _hold_rows(frame.iloc[:first])
    out = pd.concat([head, *pieces])
    check_output(strategy, frame, out)
    return out


def _hold_rows(idx_frame: pd.DataFrame) -> pd.DataFrame:
    n = len(idx_frame)
    return pd.DataFrame(
        {
            "action": ["HOLD"] * n,
            "confidence": [0.0] * n,
            "reason": ["not trained yet"] * n,
            "evidence": [{} for _ in range(n)],
        },
        index=idx_frame.index,
    )


@dataclass
class SliceResult:
    label: str
    start: int
    end: int
    output: BacktestOutput
    block_metrics: list[dict[str, float]]


@dataclass
class WalkForwardResult:
    blocks: list[Block]
    split_idx: int | None
    slices: dict[str, SliceResult]
    signals: pd.DataFrame


def slice_metrics(out: BacktestOutput, a: int, b: int) -> dict[str, float]:
    """Metrics of equity rows [a, b) of an engine run (initial equity = equity before row a)."""
    eq = out.equity["equity"].to_numpy()
    e0 = out.params.initial_equity if a == 0 else float(eq[a - 1])
    ts0, ts1 = out.equity["ts"].iloc[a], out.equity["ts"].iloc[b - 1]
    pnls = [
        t.pnl
        for t in out.trades
        if t.exit_ts is not None and t.pnl is not None and ts0 <= t.exit_ts <= ts1
    ]
    return compute_metrics(
        eq[a:b], e0, out.params.periods_per_year, trade_pnls=pnls,
        in_position=out.in_position[a:b], traded_notional=float(out.traded_by_bar[a:b].sum()),
    )  # fmt: skip


def run_walkforward(
    bars: pd.DataFrame,
    strategy: Strategy,
    costs: EquityCosts,
    params: BacktestParams,
    *,
    symbol: str,
    min_train: int,
    test_block: int,
    split_date: date | None = None,
    rolling: int | None = None,
    embargo: int = 0,
    ctx: IndicatorContext | None = None,
    short_ok: np.ndarray | None = None,
    session_dates: np.ndarray | None = None,
) -> WalkForwardResult:
    """With `session_dates` (intraday profiles) `min_train` and `test_block` count sessions."""
    n = len(bars)
    split_idx = split_index(bars.index, split_date) if split_date is not None else None  # type: ignore[arg-type]
    if split_idx is not None and not 0 < split_idx < n:
        split_idx = None if split_idx >= n else split_idx
    purge = int(getattr(strategy, "purge", 0))
    if session_dates is not None:
        sd = np.asarray(session_dates)
        if split_idx is not None and 0 < split_idx < n:
            # snap the split forward to the first bar of a session so no block straddles it
            while split_idx < n and sd[split_idx] == sd[split_idx - 1]:
                split_idx += 1
            if split_idx >= n:
                split_idx = None
        blocks = make_blocks_by_day(
            sd, min_train_days=min_train, test_block_days=test_block, purge=purge,
            embargo=embargo, rolling=rolling, split_idx=split_idx,
        )  # fmt: skip
    else:
        blocks = make_blocks(
            n,
            min_train=min_train,
            test_block=test_block,
            purge=purge,
            embargo=embargo,
            rolling=rolling,
            split_idx=split_idx,
        )
    if not blocks:
        raise ValueError(f"{n} bars is too few for min_train={min_train}")
    sig = block_signals(strategy, bars, blocks, ctx)
    first = blocks[0].test_start
    slices: dict[str, SliceResult] = {}

    def run_slice(label: str, a: int, b: int) -> None:
        if b - a < 2:
            return
        out = run_backtest(
            bars,
            sig,
            costs,
            params,
            symbol=symbol,
            strategy_key=strategy.key,
            start=a,
            end=b,
            short_ok=short_ok,
        )
        bm = [
            slice_metrics(out, x.test_start - a, x.test_end - a)
            for x in blocks
            if x.test_start >= a and x.test_end <= b
        ]
        slices[label] = SliceResult(label, a, b, out, bm)

    run_slice("full", first, n)
    if split_idx is not None:
        run_slice("validation", first, min(split_idx, n))
        oos_start = max(split_idx, first)
        run_slice("oos", oos_start, n)
    return WalkForwardResult(blocks, split_idx, slices, sig)
