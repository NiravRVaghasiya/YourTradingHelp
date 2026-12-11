"""Short side (spec 6.6.1, 6.5): fills, mirrored stops, carry costs, flips, eligibility."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from yourtradinghelp.backtest.costs import (
    CfdCosts,
    CryptoCosts,
    EquityCosts,
    FxCosts,
    get_cost_model,
)
from yourtradinghelp.backtest.engine import BacktestParams, run_backtest
from yourtradinghelp.core.config import CostsCfg, Instrument
from yourtradinghelp.risk.shorts import short_eligible

NO_OVERLAY = BacktestParams(apply_risk_overlay=False, allow_short=True)


def mkbars(o: list[float], h: list[float], lo: list[float], c: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(c), freq="D", tz="UTC")
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 1e6}, index=idx)
    df["close_ts"] = idx + pd.Timedelta(hours=21)
    return df


def flat(prices: list[float], rng: float = 0.5) -> pd.DataFrame:
    return mkbars(prices, [p + rng for p in prices], [p - rng for p in prices], prices)


def sig(b: pd.DataFrame, acts: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"action": acts}, index=b.index)


def run(b: pd.DataFrame, acts: list[str], costs: EquityCosts, p: BacktestParams = NO_OVERLAY, **kw):  # type: ignore[no-untyped-def]
    return run_backtest(b, sig(b, acts), costs, p, symbol="X", strategy_key="t", **kw)


def test_short_profits_when_price_falls_and_is_a_short_trade() -> None:
    b = flat([100, 100, 90, 80, 80, 80])
    out = run(b, ["SELL", "HOLD", "HOLD", "BUY", "HOLD", "HOLD"], EquityCosts(0, 0))
    t = out.trades[0]
    assert t.side == "SHORT" and t.entry_px == 100 and t.exit_px == 80 and t.exit_reason == "signal"
    assert t.pnl is not None and abs(t.pnl - 20 * t.qty) < 1e-6
    # BUY after the cover flips to a long at the same open
    assert out.trades[1].side == "LONG" and out.trades[1].exit_ts is None
    assert out.equity["equity"].iloc[-1] > 100_000


def test_short_loses_when_price_rises_and_pays_costs_on_both_sides() -> None:
    b = flat([100, 100, 110, 110])
    out = run(b, ["SELL", "HOLD", "BUY", "HOLD"], EquityCosts(10, 5))
    t = out.trades[0]
    assert t.entry_px < 100 < 110 < t.exit_px  # slippage moves each fill against the trader
    assert t.pnl is not None and t.pnl < -10 * t.qty


def test_short_stop_and_target_are_mirrored_and_a_gap_fills_at_the_open() -> None:
    p = BacktestParams(allow_short=True, k_stop=1.0, k_target=2.0, max_position_pct=0.2)
    n = 40
    base = [100.0] * n
    b = mkbars(base, [100.5] * n, [99.5] * n, base)
    acts = ["HOLD"] * n
    acts[25] = "SELL"
    h = b["high"].to_numpy().copy()
    o = b["open"].to_numpy().copy()
    h[28] = 130.0  # spikes above the stop
    o[28] = 100.0
    b2 = mkbars(list(o), list(h), list(b["low"]), base)
    out = run(b2, acts, EquityCosts(0, 0), p)
    t = out.trades[0]
    assert t.side == "SHORT" and t.exit_reason == "stop"
    assert t.exit_px > 100 and t.pnl is not None and t.pnl < 0
    # lockout: the state is still SELL, so no re-entry
    assert len(out.trades) == 1
    # a gap through the stop fills at the open, not at the stop
    o3 = o.copy()
    o3[28] = 120.0
    h3 = h.copy()
    h3[28] = 125.0
    b3 = mkbars(list(o3), list(h3), list(b["low"]), base)
    t3 = run(b3, acts, EquityCosts(0, 0), p).trades[0]
    assert t3.exit_px == 120.0
    # target for a short is below the entry
    lo = b["low"].to_numpy().copy()
    lo[28] = 90.0
    h2 = b["high"].to_numpy().copy()
    b4 = mkbars(list(o), list(h2), list(lo), base)
    t4 = run(b4, acts, EquityCosts(0, 0), p).trades[0]
    assert t4.exit_reason == "target" and t4.exit_px < t4.entry_px


def test_equity_borrow_is_charged_per_day_on_short_notional_only() -> None:
    b = flat([100.0] * 12)
    acts = ["SELL"] + ["HOLD"] * 11
    p = BacktestParams(apply_risk_overlay=False, allow_short=True, periods_per_year=252)
    short = run(b, acts, EquityCosts(0, 0, borrow_bps=50), p)
    free = run(b, acts, EquityCosts(0, 0), p)
    cost = free.equity["equity"].iloc[-1] - short.equity["equity"].iloc[-1]
    q = short.trades[0].qty
    days = 11  # bars 1 to 11: charged on the entry bar too
    assert abs(cost - q * 100 * 0.005 / 252 * days) < 1e-6 * q * 100
    long_only = run(b, ["BUY"] + ["HOLD"] * 11, EquityCosts(0, 0, borrow_bps=50), p)
    assert abs(long_only.equity["equity"].iloc[-1] - 100_000) < 1e-9  # a long pays no borrow


def test_fx_swap_short_cfd_and_crypto_carry_models() -> None:
    mon = datetime(2024, 1, 2, 20, 0, tzinfo=UTC)  # Tuesday: the 17:00 New York roll follows
    nxt = mon + timedelta(days=1)  # through Wednesday's roll (triple)
    fx = FxCosts(0.0, 0.0, "fx", 0.0, 0.0001, -1.0, swap_short=0.5)
    assert fx.holding_cost(mon, nxt, 100_000, 1.1, side=-1) < 0  # a credit
    assert fx.holding_cost(mon, nxt, 100_000, 1.1, side=1) > 0
    assert fx.has_short_cost and fx.short_carry_annual(1.1) == 0.0
    cfd = CfdCosts(0.0, 0.0, "cfd", 0.0, 0.05)
    assert cfd.holding_cost(mon, nxt, 10, 1000.0, side=-1) > 0
    perp = CryptoCosts(5.0, 5.0, "crypto", 0.0, True, 0.0001)
    assert perp.holding_cost(mon, nxt, 1.0, 30_000.0, side=-1) == 0.0  # no funding credit
    neg = CryptoCosts(5.0, 5.0, "crypto", 0.0, True, -0.0001)
    assert neg.holding_cost(mon, nxt, 1.0, 30_000.0, side=-1) > 0
    spot = CryptoCosts(5.0, 5.0, "crypto", 0.0, False, 0.0, short_borrow_annual=0.1)
    assert (
        abs(spot.holding_cost(mon, nxt, 1.0, 30_000.0, side=-1, bar_days=1.0) - 30_000 * 0.1 / 365)
        < 1e-9
    )
    assert spot.holding_cost(mon, nxt, 1.0, 30_000.0, side=1, bar_days=1.0) == 0.0


def test_cost_model_reads_instrument_borrow_and_hard_to_borrow_rate() -> None:
    inst = Instrument(symbol="AAA", asset_class="equity", calendar="xnys", borrow_bps_annual=50)
    assert get_cost_model("equity", CostsCfg(), inst, symbol="AAA").borrow_bps == 50
    m = get_cost_model(
        "equity", CostsCfg(), None, symbol="HTB", shorts={"hard_to_borrow": {"HTB": 800}}
    )
    assert m.borrow_bps == 800


def test_eligibility_dollar_volume_price_and_hard_to_borrow() -> None:
    n = 40
    idx = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    bars = pd.DataFrame({"close": 50.0, "volume": 1_000_000.0}, index=idx)
    cfg = {"min_dollar_volume": 20_000_000, "min_price": 5}
    ok = short_eligible(bars, "equity", cfg, "AAA")
    assert not ok[:19].any() and ok[19:].all()  # needs a full 20-bar window
    thin = bars.assign(volume=100_000.0)
    assert not short_eligible(thin, "equity", cfg, "AAA").any()
    cheap = bars.assign(close=4.0, volume=10_000_000.0)
    assert not short_eligible(cheap, "etf_index", cfg, "AAA").any()
    assert not short_eligible(bars, "equity", {"hard_to_borrow": ["AAA"]}, "AAA").any()
    assert not short_eligible(bars, "equity", {"hard_to_borrow": {"AAA": None}}, "AAA").any()
    assert short_eligible(thin, "fx", cfg, "EURUSD").all()  # FX is not screened


def test_ineligible_short_signal_is_not_sized() -> None:
    b = flat([100.0] * 8)
    acts = ["SELL"] + ["HOLD"] * 7
    out = run(b, acts, EquityCosts(0, 0), short_ok=np.zeros(8, dtype=bool))
    assert out.trades == []
    out2 = run(b, acts, EquityCosts(0, 0), short_ok=np.ones(8, dtype=bool))
    assert out2.trades and out2.trades[0].side == "SHORT"


def test_long_only_run_ignores_sell_as_before() -> None:
    b = flat([100, 100, 110, 110, 110])
    p = BacktestParams(apply_risk_overlay=False)  # allow_short False
    out = run(b, ["BUY", "HOLD", "SELL", "HOLD", "HOLD"], EquityCosts(0, 0), p)
    assert [t.side for t in out.trades] == ["LONG"]
    assert out.equity["equity"].iloc[-1] == out.equity["equity"].iloc[3]


def test_short_size_includes_expected_carry() -> None:
    n = 40
    b = mkbars([100.0] * n, [101.0] * n, [99.0] * n, [100.0] * n)
    acts = ["HOLD"] * n
    acts[25] = "SELL"
    acts[26] = "SELL"
    p = BacktestParams(allow_short=True, risk_per_trade=0.01, k_stop=2.0, max_position_pct=1.0)
    plain = run(b, acts, EquityCosts(0, 0), p).trades[0].qty
    costly = run(b, acts, EquityCosts(0, 0, borrow_bps=2000), p).trades[0].qty
    assert costly < plain
