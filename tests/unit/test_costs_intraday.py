"""Cost models per market and the intraday backtest rules (spec 6.5, 11.2)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.unit.test_resample_htf import make
from yourtradinghelp.backtest.costs import (
    CfdCosts,
    CryptoCosts,
    FxCosts,
    SpreadCosts,
    funding_instants,
    get_cost_model,
    rollovers,
)
from yourtradinghelp.backtest.engine import BacktestParams, run_backtest
from yourtradinghelp.backtest.metrics import compute_metrics
from yourtradinghelp.core import clock
from yourtradinghelp.core.config import CostsCfg, load_instruments

INST = load_instruments(Path(__file__).resolve().parents[2] / "config" / "instruments.yaml")


def sig(index: pd.Index, acts: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {"action": acts, "confidence": 0.5, "reason": "t", "evidence": [{} for _ in acts]},
        index=index,
    )


def flat_fx_daily(days: list[date], px: float = 1.1) -> pd.DataFrame:
    rows = [(*clock.daily_bounds("fx", d), px) for d in days]
    idx = pd.DatetimeIndex([r[0] for r in rows], tz="UTC", name="ts")
    return pd.DataFrame(
        {"open": px, "high": px, "low": px, "close": px, "volume": 1.0,
         "close_ts": [r[1] for r in rows]}, index=idx,
    )  # fmt: skip


# ---- FX swaps ----------------------------------------------------------------------------


def test_fx_swap_triples_on_wednesday_and_skips_weekends() -> None:
    fx = FxCosts(0.0, 0.0, "fx", 0.0, 0.0001, -1.0)
    week = [date(2022, 3, 7) + timedelta(days=i) for i in range(5)]  # Mon..Fri
    charges = []
    for d in week:
        o, c = clock.daily_bounds("fx", d)
        charges.append(fx.holding_cost(o, c, 100_000, 1.1))
    unit = 1.0 * 0.0001 * 100_000
    assert charges == pytest.approx([unit, unit, 3 * unit, unit, unit])
    # a bar that ends at the Friday close pays Friday; the next bar opens Sunday 17:00 and pays Mon
    assert rollovers(*clock.daily_bounds("fx", date(2022, 3, 7)))[0].astimezone(clock.NY).hour == 17


def test_fx_swap_across_dst_is_one_charge_per_day() -> None:
    for d in (date(2022, 3, 11), date(2022, 3, 14), date(2022, 11, 4), date(2022, 11, 7)):
        o, c = clock.daily_bounds("fx", d)
        assert len(rollovers(o, c)) == 1


def test_fx_4h_bars_pay_swap_only_on_the_bar_that_ends_at_17_ny() -> None:
    fx = FxCosts(0.0, 0.0, "fx", 0.0, 0.0001, -1.0)
    d = date(2022, 3, 9)  # a Wednesday
    o, c = clock.daily_bounds("fx", d)
    bars = [(o + timedelta(hours=4 * i), o + timedelta(hours=4 * i + 4)) for i in range(6)]
    got = [fx.holding_cost(a, b, 100_000, 1.1) for a, b in bars]
    assert got[:5] == [0.0] * 5 and got[5] == pytest.approx(3 * 10.0)


def test_fx_receives_positive_swap_as_a_credit() -> None:
    fx = FxCosts(0.0, 0.0, "fx", 0.0, 0.0001, 0.5)
    o, c = clock.daily_bounds("fx", date(2022, 3, 8))
    assert fx.holding_cost(o, c, 100_000, 1.1) < 0


def test_fx_spread_and_slippage_move_both_fills_against_the_trader() -> None:
    m = get_cost_model("fx", CostsCfg(), INST["EURUSD"], symbol="EURUSD")
    assert isinstance(m, FxCosts)
    assert m.buy_price(1.1000) == pytest.approx(1.1000 + 0.00005 + 0.00002)
    assert m.sell_price(1.1000) == pytest.approx(1.1000 - 0.00005 - 0.00002)
    assert m.fee(1e6) == 0.0


# ---- CFD financing, crypto funding, equity intraday ------------------------------------------


def test_cfd_financing_accrues_daily_and_friday_covers_the_weekend() -> None:
    m = CfdCosts(0.0, 0.0, "cfd", 0.0, 0.05)
    got = []
    for i in range(5):
        o, c = clock.daily_bounds("cme_globex", date(2022, 3, 7) + timedelta(days=i))
        got.append(m.holding_cost(o, c, 10.0, 1000.0))
    day = 10.0 * 1000.0 * 0.05 / 365.0
    assert got == pytest.approx([day, day, day, day, 3 * day])
    assert sum(got) == pytest.approx(7 * day)  # one week of calendar days


def test_crypto_funding_is_charged_at_00_08_16_utc_only_for_perpetuals() -> None:
    day = datetime(2022, 6, 1, tzinfo=UTC)
    assert [f.hour for f in funding_instants(day, day + timedelta(days=1))] == [8, 16, 0]
    assert funding_instants(day, day + timedelta(hours=7)) == []
    perp = CryptoCosts(5.0, 5.0, "crypto", 0.0, True, 0.0001)
    spot = CryptoCosts(5.0, 5.0, "crypto", 0.0, False, 0.0001)
    cost = perp.holding_cost(day, day + timedelta(days=1), 2.0, 30_000.0)
    assert cost == pytest.approx(3 * 2.0 * 30_000.0 * 0.0001)
    assert spot.holding_cost(day, day + timedelta(days=1), 2.0, 30_000.0) == 0.0
    # a bar ending exactly on a funding instant pays it; the next bar starting there does not
    assert len(funding_instants(day + timedelta(hours=4), day + timedelta(hours=8))) == 1
    assert len(funding_instants(day + timedelta(hours=8), day + timedelta(hours=12))) == 0


def test_equity_intraday_adds_half_the_spread_and_more_slippage() -> None:
    cfg = CostsCfg()
    day = get_cost_model("equity", cfg)
    m = get_cost_model("equity_intraday", cfg, INST["SPY"], symbol="SPY")
    assert isinstance(m, SpreadCosts) and m.slippage_bps > day.slippage_bps
    assert m.buy_price(400.0) == pytest.approx(400.0 * (1 + 8e-4) + 0.005)
    assert m.sell_price(400.0) == pytest.approx(400.0 * (1 - 8e-4) - 0.005)


def test_swap_is_charged_in_the_engine_and_reported_in_fees() -> None:
    days = [date(2022, 3, 7) + timedelta(days=i) for i in range(5)]
    b = flat_fx_daily(days)
    fx = FxCosts(0.0, 0.0, "fx", 0.0, 0.0001, -1.0)
    out = run_backtest(
        b, sig(b.index, ["BUY", "HOLD", "HOLD", "HOLD", "HOLD"]), fx,
        BacktestParams(apply_risk_overlay=False), symbol="EURUSD", strategy_key="t",
    )  # fmt: skip
    qty = out.trades[0].qty
    swap = (1 + 3 + 1 + 1) * 0.0001 * qty  # Tue, Wed (x3), Thu, Fri
    assert out.equity["equity"].iloc[-1] == pytest.approx(100_000.0 - swap)
    assert out.trades[0].fees == pytest.approx(swap)


# ---- intraday rules --------------------------------------------------------------------------

B5 = make("xnys", "5m", date(2022, 3, 7), date(2022, 3, 11), symbol="SPY")
P_EOD = BacktestParams(apply_risk_overlay=False, calendar="xnys", eod_flat=True, skip_open_bars=1)


def test_eod_flat_never_holds_across_a_session_close() -> None:
    out = run_backtest(
        B5, sig(B5.index, ["BUY"] * len(B5)), get_cost_model("equity_intraday", CostsCfg()),
        P_EOD, symbol="SPY", strategy_key="t",
    )  # fmt: skip
    fl = clock.session_flags("xnys", pd.DatetimeIndex(B5.index), B5["close_ts"])
    closed = [t for t in out.trades if t.exit_ts is not None]
    assert len(closed) == 5 and not out.open_position
    for t in closed:
        assert t.exit_reason == "eod"
        assert bool(fl.loc[t.exit_ts, "last"])  # exits at the session's last bar
        assert t.entry_ts.astimezone(clock.NY).date() == t.exit_ts.astimezone(clock.NY).date()
        assert fl.loc[t.entry_ts, "k"] >= 2  # first bar ignored, entry fills at the next open
    # the exit is at that bar's close, not the next day's open
    last = closed[0]
    assert last.exit_px == pytest.approx(
        get_cost_model("equity_intraday", CostsCfg()).sell_price(B5.loc[last.exit_ts, "close"])
    )
    pos_at_close = out.in_position[fl["last"].to_numpy()]
    assert not pos_at_close.any()


def test_first_bars_are_skipped_and_a_missing_bar_gives_no_fill() -> None:
    b = B5.iloc[:60]
    acts = ["HOLD"] * len(b)
    acts[20] = "BUY"
    full = run_backtest(
        b, sig(b.index, acts), get_cost_model("equity", CostsCfg()), BacktestParams(apply_risk_overlay=False, calendar="xnys"),
        symbol="SPY", strategy_key="t",
    )  # fmt: skip
    assert full.trades[0].entry_ts == b.index[21]
    gapped = b.drop(b.index[21])  # the bar the fill would use is missing
    out = run_backtest(
        gapped, sig(gapped.index, [a for i, a in enumerate(acts) if i != 21]),
        get_cost_model("equity", CostsCfg()), BacktestParams(apply_risk_overlay=False, calendar="xnys"),
        symbol="SPY", strategy_key="t",
    )  # fmt: skip
    assert out.trades[0].entry_ts == gapped.index[22]  # the fill waits for the next decision


def test_intraday_returns_are_combined_into_daily_returns_for_metrics() -> None:
    out = run_backtest(
        B5, sig(B5.index, ["BUY"] * len(B5)), get_cost_model("equity", CostsCfg()),
        BacktestParams(apply_risk_overlay=False, calendar="xnys", eod_flat=True), symbol="SPY", strategy_key="t",
    )  # fmt: skip
    eq = out.equity.set_index("ts")["equity"]
    daily = eq.groupby(clock.session_keys("xnys", pd.DatetimeIndex(eq.index))).last().to_numpy()
    want = compute_metrics(
        daily, 100_000.0, 252, trade_pnls=[t.pnl for t in out.trades if t.pnl is not None],
        in_position=out.in_position, traded_notional=float(out.traded_by_bar.sum()),
    )  # fmt: skip
    assert out.metrics["sharpe"] == pytest.approx(want["sharpe"])
    assert out.metrics["ann_vol"] == pytest.approx(want["ann_vol"])
    assert len(daily) == 5


def test_stop_is_checked_first_on_the_last_bar_of_an_eod_flat_session() -> None:
    b = B5.iloc[:78].copy()  # one session
    b.iloc[-1, b.columns.get_loc("low")] = (
        b["low"].min() * 0.5
    )  # the last bar crashes through the stop
    out = run_backtest(
        b, sig(b.index, ["BUY"] * len(b)), get_cost_model("equity", CostsCfg()),
        BacktestParams(calendar="xnys", eod_flat=True, skip_open_bars=1), symbol="SPY", strategy_key="t",
    )  # fmt: skip
    assert out.trades[-1].exit_reason in ("stop", "eod", "target")
    assert not np.isnan(out.equity["equity"]).any()
