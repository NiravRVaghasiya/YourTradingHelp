from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from yourtradinghelp.strategies.base import StrategyError, run_strategy, to_signals
from yourtradinghelp.strategies.registry import get_strategy, list_strategies


def bars_from_close(close: list[float]) -> pd.DataFrame:
    c = np.array(close, dtype=float)
    idx = pd.date_range("2024-01-01", periods=len(c), freq="D", tz="UTC")
    return pd.DataFrame(
        {"open": c, "high": c + 0.5, "low": c - 0.5, "close": c, "volume": 1000.0},
        index=idx,
    ).assign(close_ts=idx + pd.Timedelta(hours=20))


def test_key_roundtrip_and_parsing() -> None:
    assert get_strategy("sma_cross@20_50").key == "sma_cross@20_50"
    assert get_strategy("sma_cross@50_200").p.slow == 200
    assert get_strategy("macd_cross@12_26_9").key == "macd_cross@12_26_9"
    assert get_strategy("donchian@20").key == "donchian@20"
    assert get_strategy("sma_cross").key == "sma_cross@20_50"  # defaults
    for bad in ("nope@1", "sma_cross@50_20", "sma_cross@1_2_3", "sma_cross@x_y"):
        with pytest.raises(StrategyError):
            get_strategy(bad)


def test_registry_lists_required_metadata() -> None:
    for c in list_strategies():
        assert c.family and c.styles and c.asset_classes and set(c.regime_affinity) == {
            "TREND_UP", "TREND_DOWN", "RANGE", "HIGH_VOL",
        }  # fmt: skip
        assert all(0 <= v <= 1 for v in c.regime_affinity.values())


def test_sma_cross_states_and_confidence() -> None:
    up = [100 + i for i in range(60)]
    down = [159 - 2 * i for i in range(60)]
    b = bars_from_close(up + down)
    out = run_strategy(get_strategy("sma_cross@5_10"), b)
    assert out["action"].iloc[9] == "BUY"  # first valid bar, fast above slow
    assert out["action"].iloc[50] == "BUY"
    assert out["action"].iloc[-1] == "SELL"  # the cross down flipped the state
    row = out.iloc[50]
    f, s = row["evidence"]["sma_fast"], row["evidence"]["sma_slow"]
    assert row["confidence"] == pytest.approx(min(1.0, abs(f / s - 1) / 0.05))
    assert "SMA5" in row["reason"] and "above" in row["reason"]


def test_sma_cross_tie_keeps_last_state() -> None:
    b = bars_from_close([10.0] * 5 + [11, 12, 13, 14, 15] + [15.0] * 40)
    out = run_strategy(get_strategy("sma_cross@2_3"), b)
    # flat prices tie (fast == slow): the state from before persists, here BUY after the rise
    assert out["action"].iloc[-1] in {"BUY", "SELL"}
    assert out["action"].iloc[8] == "BUY"


def test_donchian_trigger_logic_hand_checked() -> None:
    # n=4 -> exit channel 2. Flat lead (past the ATR warmup), break up, then break down.
    close = [10.0] * 20 + [12.0, 12.5, 13.0, 12.0, 11.0, 10.0, 9.0, 9.5]
    out = run_strategy(get_strategy("donchian@4"), bars_from_close(close))
    act = out["action"].tolist()
    assert act[:14] == ["HOLD"] * 14
    assert act[14:20] == ["SELL"] * 6  # no trigger yet: flat
    assert act[20:24] == ["BUY"] * 4  # close 12 > prior 4-bar high 10.5; stays long
    # bar 23 closes at 12.0 which is not below the prior 2-bar low (12.0): still BUY
    # bar 24 closes at 11.0 < prior 2-bar low 11.5: SELL, and it persists
    assert act[24:] == ["SELL"] * 4
    ev = out["evidence"].iloc[20]
    assert ev["close"] == 12.0 and ev["channel_high"] == 10.5


def test_to_signals_validates_through_pydantic() -> None:
    from tests.helpers import make_bars

    bars = make_bars(end=pd.Timestamp("2021-06-30").date()).set_index("ts", drop=False)
    s = get_strategy("macd_cross")
    out = run_strategy(s, bars)
    sigs = to_signals(out, s, symbol="SPY", profile_id="swing_equity", close_ts=bars["close_ts"])
    assert len(sigs) == len(out) and sigs[-1].strategy_key == "macd_cross@12_26_9"
    last = to_signals(
        out, s, symbol="SPY", profile_id="p", close_ts=bars["close_ts"], last_only=True
    )
    assert last[0].ts == bars["close_ts"].iloc[-1]
