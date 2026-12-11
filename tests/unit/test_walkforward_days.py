"""Walk-forward blocks counted in sessions for intraday profiles (spec 6.5, Week 8)."""

from __future__ import annotations

import numpy as np

from yourtradinghelp.backtest.walkforward import make_blocks_by_day


def dates(days: int, per_day: int) -> np.ndarray:
    return np.repeat(np.arange(days), per_day)


def test_blocks_start_on_session_boundaries_and_hold_whole_days() -> None:
    sd = dates(60, 10)
    blocks = make_blocks_by_day(sd, min_train_days=20, test_block_days=5)
    assert blocks[0].test_start == 20 * 10
    for b in blocks:
        assert b.test_start % 10 == 0
        assert (b.test_end - b.test_start) % 10 == 0
        assert b.train_end == b.test_start  # no purge, expanding from bar 0
    assert blocks[-1].test_end == len(sd)
    assert all(a.test_end == b.test_start for a, b in zip(blocks, blocks[1:], strict=False))
    assert [b.test_end - b.test_start for b in blocks[:-1]] == [50] * (len(blocks) - 1)


def test_blocks_never_straddle_the_split_and_are_labelled() -> None:
    sd = dates(60, 10)
    split = 33 * 10
    blocks = make_blocks_by_day(sd, min_train_days=20, test_block_days=5, split_idx=split)
    for b in blocks:
        assert not (b.test_start < split < b.test_end)
        assert b.label == ("validation" if b.test_end <= split else "oos")
    assert {b.label for b in blocks} == {"validation", "oos"}


def test_purge_moves_the_training_end_back_in_bars() -> None:
    sd = dates(40, 6)
    b = make_blocks_by_day(sd, min_train_days=10, test_block_days=5, purge=4)[0]
    assert b.train_end == b.test_start - 4


def test_too_few_sessions_gives_no_block() -> None:
    assert make_blocks_by_day(dates(10, 5), min_train_days=20, test_block_days=5) == []
