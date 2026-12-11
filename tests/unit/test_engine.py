"""Backtest engine: fills, costs, stops, gaps, lockout, benchmark and metrics (spec 6.5)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from yourtradinghelp.backtest.costs import EquityCosts, get_cost_model
from yourtradinghelp.backtest.engine import BacktestParams, run_backtest
from yourtradinghelp.backtest.metrics import compute_metrics
from yourtradinghelp.core.config import CostsCfg

ZERO = EquityCosts(0.0, 0.0)
NO_OVERLAY = BacktestParams(apply_risk_overlay=False)


def mkbars(o: list[float], h: list[float], lo: list[float], c: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(c), freq="D", tz="UTC")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 1.0}, index=idx)


def flat_bars(prices: list[float], rng: float = 0.5) -> pd.DataFrame:
    return mkbars(prices, [p + rng for p in prices], [p - rng for p in prices], prices)


def sig(bars: pd.DataFrame, actions: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"action": actions}, index=bars.index)


def test_decision_at_close_fills_at_next_open() -> None:
    b = mkbars(
        [10, 10, 20, 20, 20], [10, 10, 20, 20, 20], [10, 10, 20, 20, 20], [10, 10, 20, 20, 20]
    )
    out = run_backtest(
        b,
        sig(b, ["HOLD", "BUY", "BUY", "SELL", "SELL"]),
        ZERO,
        NO_OVERLAY,
        symbol="X",
        strategy_key="t",
    )
    t = out.trades[0]
    assert (
        t.entry_ts == b.index[2] and t.entry_px == 20.0
    )  # decided at close of bar 1, filled at open of bar 2
    assert (
        t.exit_ts == b.index[4] and t.exit_reason == "signal"
    )  # SELL at close of bar 3, fills at open of bar 4
    # buying at 20 after the signal bar closed at 10: the jump is NOT captured
    assert out.equity["equity"].iloc[-1] == pytest.approx(100_000.0)


def test_costs_and_slippage_applied_both_sides() -> None:
    b = flat_bars([100.0] * 6, rng=0.0)
    costs = EquityCosts(fee_bps=10, slippage_bps=5)
    out = run_backtest(
        b,
        sig(b, ["BUY", "BUY", "SELL", "SELL", "SELL", "SELL"]),
        costs,
        NO_OVERLAY,
        symbol="X",
        strategy_key="t",
    )
    t = out.trades[0]
    assert t.entry_px == pytest.approx(100.05) and t.exit_px == pytest.approx(99.95)
    q = 100_000 / (100.05 * 1.001)
    assert t.qty == pytest.approx(q)
    fees = q * 100.05 * 0.001 + q * 99.95 * 0.001
    assert t.fees == pytest.approx(fees)
    assert t.pnl == pytest.approx((99.95 - 100.05) * q - fees)
    assert t.slippage == pytest.approx(q * 0.05 + q * 0.05)
    assert out.equity["equity"].iloc[-1] == pytest.approx(100_000 + t.pnl)


def test_zero_edge_daily_trader_loses_about_the_fees() -> None:
    n = 200
    b = flat_bars([100.0] * n, rng=0.0)
    acts = ["BUY" if i % 2 == 0 else "SELL" for i in range(n)]
    out = run_backtest(
        b, sig(b, acts), EquityCosts(10, 5), NO_OVERLAY, symbol="X", strategy_key="t"
    )
    closed = len([t for t in out.trades if t.exit_ts])
    loss = 1 - out.equity["equity"].iloc[-1] / 100_000
    per_round_trip = 2 * 0.0015  # (fee 10 bps + slippage 5 bps) per side, both sides
    assert closed >= 90
    assert loss == pytest.approx(1 - (1 - per_round_trip) ** closed, rel=0.02)


def test_stop_set_from_fill_open_and_gap_fills_at_open() -> None:
    # 14 flat bars give ATR(14) = 1.0 (range 1.0 each bar); BUY decided on bar 14, fill at open of 15
    n0 = 15
    o = [100.0] * n0 + [100.0, 100.0, 90.0, 90.0]
    h = [100.5] * n0 + [100.5, 100.5, 91.0, 91.0]
    lo = [99.5] * n0 + [99.5, 99.5, 89.0, 89.0]
    c = [100.0] * n0 + [100.0, 100.0, 90.0, 90.0]
    b = mkbars(o, h, lo, c)
    acts = ["SELL"] * 14 + ["BUY"] * 5
    p = BacktestParams(apply_risk_overlay=True, target_enabled=False)
    out = run_backtest(b, sig(b, acts), ZERO, p, symbol="X", strategy_key="t")
    t = out.trades[0]
    assert t.entry_px == 100.0
    atr = 1.0
    assert t.exit_reason == "stop" and t.exit_ts == b.index[17]
    # stop = 100 - 2*ATR = 98; bar 17 opens at 90, below the stop -> fills at the OPEN
    assert t.exit_px == 90.0
    # size: 1% risk * 100 / (2 * ATR) = 0.5 -> capped by 20% of equity
    assert t.qty * 100.0 == pytest.approx(0.20 * 100_000, rel=1e-9)
    assert atr == 1.0


def test_target_gap_fills_at_target_not_better_open() -> None:
    n0 = 15
    o = [100.0] * n0 + [100.0, 110.0, 110.0]
    h = [100.5] * n0 + [100.5, 111.0, 111.0]
    lo = [99.5] * n0 + [99.5, 109.0, 109.0]
    c = [100.0] * n0 + [100.0, 110.0, 110.0]
    b = mkbars(o, h, lo, c)
    out = run_backtest(
        b, sig(b, ["SELL"] * 14 + ["BUY"] * 4), ZERO, BacktestParams(), symbol="X", strategy_key="t"
    )
    t = out.trades[0]
    assert t.exit_reason == "target" and t.exit_px == 103.0  # 100 + 3*ATR(1.0), below the 110 open


def test_stop_and_target_on_one_bar_stop_wins() -> None:
    n0 = 15
    o = [100.0] * n0 + [100.0, 100.0, 100.0]
    h = [100.5] * n0 + [100.5, 120.0, 120.0]
    lo = [99.5] * n0 + [99.5, 80.0, 80.0]
    c = [100.0] * n0 + [100.0, 100.0, 100.0]
    b = mkbars(o, h, lo, c)
    out = run_backtest(
        b, sig(b, ["SELL"] * 14 + ["BUY"] * 4), ZERO, BacktestParams(), symbol="X", strategy_key="t"
    )
    t = out.trades[0]
    assert t.exit_reason == "stop" and t.exit_px == 98.0


def test_stop_on_the_entry_bar() -> None:
    n0 = 15
    o = [100.0] * n0 + [100.0, 100.0]
    h = [100.5] * n0 + [100.5, 100.5]
    lo = [99.5] * n0 + [95.0, 95.0]  # entry bar's low pierces the stop at 98
    c = [100.0] * n0 + [97.0, 97.0]
    b = mkbars(o, h, lo, c)
    out = run_backtest(
        b, sig(b, ["SELL"] * 14 + ["BUY"] * 3), ZERO, BacktestParams(), symbol="X", strategy_key="t"
    )
    t = out.trades[0]
    assert t.entry_ts == t.exit_ts == b.index[15] and t.exit_reason == "stop" and t.exit_px == 98.0


def _stop_series(reenter: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    n0 = 15
    o = [100.0] * n0 + [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    h = [100.5] * n0 + [100.5] * 8
    lo = [99.5] * n0 + [99.5, 97.0, 99.5, 99.5, 99.5, 99.5, 99.5, 99.5]  # bar 16 stops out (98)
    c = [100.0] * (n0 + 8)
    b = mkbars(o, h, lo, c)
    acts = ["SELL"] * 14 + ["BUY"] * 5 + ["SELL", "SELL", "BUY", "BUY"]
    return b, sig(b, acts)


def test_lockout_after_stop_until_state_resets() -> None:
    b, s = _stop_series(False)
    p = BacktestParams(reenter_after_stop=False, target_enabled=False)
    out = run_backtest(b, s, ZERO, p, symbol="X", strategy_key="t")
    # entry at open of bar 15; stopped out on bar 16; states BUY on bars 16-18 are locked out;
    # SELL on bar 19 resets; BUY on bar 21 fills at the open of bar 22
    assert [t.entry_ts for t in out.trades] == [b.index[15], b.index[22]]
    assert out.trades[0].exit_reason == "stop" and out.trades[0].exit_ts == b.index[16]
    assert out.open_position


def test_reenter_after_stop_true_buys_again_next_open() -> None:
    b, s = _stop_series(True)
    p = BacktestParams(reenter_after_stop=True, target_enabled=False)
    out = run_backtest(b, s, ZERO, p, symbol="X", strategy_key="t")
    assert out.trades[1].entry_ts == b.index[17]  # state still BUY after the stop: re-enter


def test_buy_and_hold_benchmark() -> None:
    b = flat_bars([100, 110, 121, 133.1], rng=0.0)
    out = run_backtest(
        b, sig(b, ["SELL"] * 4), EquityCosts(10, 0), NO_OVERLAY, symbol="X", strategy_key="t"
    )
    bh = out.equity["benchmark_equity"].to_numpy()
    q = 100_000 / (100 * 1.001)
    assert bh[-1] == pytest.approx(q * 133.1 + (100_000 - q * 100 - q * 100 * 0.001))
    assert out.metrics["total_return"] == 0.0 and out.benchmark_metrics["total_return"] > 0.3
    assert out.comparison["excess_cagr"] < 0


def test_open_position_at_end_is_marked_not_closed() -> None:
    b = flat_bars([100, 100, 100, 110], rng=0.0)
    out = run_backtest(b, sig(b, ["BUY"] * 4), ZERO, NO_OVERLAY, symbol="X", strategy_key="t")
    assert out.open_position and out.trades[-1].exit_ts is None
    assert out.equity["equity"].iloc[-1] == pytest.approx(110_000.0)
    assert out.metrics["n_trades"] == 0.0


def test_hold_keeps_previous_target() -> None:
    b = flat_bars([100.0] * 6, rng=0.0)
    out = run_backtest(
        b,
        sig(b, ["BUY", "HOLD", "HOLD", "HOLD", "HOLD", "HOLD"]),
        ZERO,
        NO_OVERLAY,
        symbol="X",
        strategy_key="t",
    )
    assert out.open_position and len(out.trades) == 1


def test_short_and_unsupported_costs_are_refused() -> None:
    with pytest.raises(NotImplementedError):
        get_cost_model("futures", CostsCfg())
    with pytest.raises(NotImplementedError):
        get_cost_model("equity", CostsCfg(slippage_model="estimated"))
    with pytest.raises(ValueError):
        get_cost_model("nope", CostsCfg())


def test_equity_is_prefix_invariant() -> None:
    """Truncating the future never changes earlier equity or trades (no look-ahead in the loop)."""
    from tests.helpers import make_bars
    from yourtradinghelp.strategies.base import run_strategy
    from yourtradinghelp.strategies.registry import get_strategy

    bars = make_bars(end=pd.Timestamp("2022-12-30").date()).set_index("ts", drop=False)
    s = get_strategy("sma_cross@20_50")
    full_sig = run_strategy(s, bars)
    p = BacktestParams()
    full = run_backtest(bars, full_sig, EquityCosts(10, 5), p, symbol="X", strategy_key=s.key)
    for t in (300, 500, 700):
        part_b = bars.iloc[:t]
        part = run_backtest(
            part_b, run_strategy(s, part_b), EquityCosts(10, 5), p, symbol="X", strategy_key=s.key
        )
        np.testing.assert_allclose(
            part.equity["equity"].to_numpy()[:-1],
            full.equity["equity"].to_numpy()[: t - 1],
            rtol=1e-9,
        )


# ---- metrics ------------------------------------------------------------------------------
def test_metrics_hand_computed() -> None:
    e = np.array([101_000.0, 100_000.0, 102_000.0])
    m = compute_metrics(
        e,
        100_000.0,
        252,
        trade_pnls=[500.0, -200.0, 300.0],
        in_position=np.array([True, True, False]),
        traded_notional=200_000.0,
    )
    r = np.array([0.01, 100_000 / 101_000 - 1, 0.02])
    assert m["total_return"] == pytest.approx(0.02)
    assert m["cagr"] == pytest.approx(1.02 ** (252 / 3) - 1)
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * math.sqrt(252))
    assert m["sortino"] == pytest.approx(
        r.mean() / math.sqrt((np.minimum(r, 0) ** 2).mean()) * math.sqrt(252)
    )
    assert m["max_drawdown"] == pytest.approx(100_000 / 101_000 - 1)
    assert m["calmar"] == pytest.approx(m["cagr"] / abs(m["max_drawdown"]))
    assert m["win_rate"] == pytest.approx(2 / 3) and m["profit_factor"] == pytest.approx(800 / 200)
    assert m["exposure"] == pytest.approx(2 / 3)
    assert m["turnover"] == pytest.approx(200_000 / (3 / 252) / e.mean())


def test_metrics_degenerate_cases() -> None:
    m = compute_metrics(
        np.full(10, 100.0),
        100.0,
        252,
        trade_pnls=[],
        in_position=np.zeros(10, bool),
        traded_notional=0.0,
    )
    assert (
        m["sharpe"] == 0.0
        and m["sortino"] == 0.0
        and m["max_drawdown"] == 0.0
        and m["calmar"] == 0.0
    )
    assert m["profit_factor"] == 0.0 and m["win_rate"] == 0.0
    allwin = compute_metrics(
        np.linspace(100, 110, 10),
        100.0,
        365,
        trade_pnls=[1.0],
        in_position=np.ones(10, bool),
        traded_notional=1.0,
    )
    assert math.isinf(allwin["profit_factor"])
    with pytest.raises(ValueError):
        compute_metrics(
            np.array([]), 100.0, 252, trade_pnls=[], in_position=np.array([]), traded_notional=0.0
        )
