"""Event-loop backtest engine (spec 6.5), long/flat, daily bars.

Execution model
  * The decision is made at the close of bar t and filled at the OPEN of t+1, plus slippage.
  * The step for bar t sees bar t and no later bar (signals are precomputed causally).
  * ATR stop/target overlay (D1): set at fill time from the fill open with the ATR known at the
    signal bar's close, fixed for the life of the trade, checked from the entry bar onward
    against that bar's high/low. Stop and target on one bar: the stop wins. A stop the bar
    gaps through fills at the open (min(open, stop)); a target gapped through fills at the
    target price, not the better open (D10).
  * Lockout (D11): after an overlay exit (stop or target) the position stays flat until the
    strategy's state leaves BUY and returns (`reenter_after_stop=False`).
  * HOLD is "no opinion": the previous target state stays.
  * Positions open at the end are marked to market and not force-closed.
Shorts (`allow_short`, spec 6.6.1): SELL opens a short when the eligibility screen passes. Stop
and target are mirrored. A short pays borrow, swap, financing or funding via the cost model.
A flip is a close and an open at the same open. Not modelled: margin, leverage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from yourtradinghelp.backtest.costs import CostModel as EquityCosts
from yourtradinghelp.backtest.metrics import compute_metrics, excess_vs_benchmark
from yourtradinghelp.core import clock
from yourtradinghelp.core.schemas import Trade
from yourtradinghelp.features import _math


def _is_intraday(idx: pd.Index, close_ts: pd.Series | None) -> bool:
    """True when bars are shorter than a day (the first bar spans under 20 hours)."""
    if close_ts is None or len(idx) == 0:
        return False
    return bool((close_ts.iloc[0] - idx[0]) < pd.Timedelta(hours=20))


@dataclass(frozen=True)
class BacktestParams:
    initial_equity: float = 100_000.0
    apply_risk_overlay: bool = True
    reenter_after_stop: bool = False
    target_enabled: bool = True  # False for strategies that hold by rule (D1)
    risk_per_trade: float = 0.01
    k_stop: float = 2.0
    k_target: float = 3.0
    max_position_pct: float = 0.20
    atr_n: int = 14
    periods_per_year: int = 252
    allow_short: bool = False
    hold_is_flat: bool = False  # tri-state strategies (`Strategy.short_capable`)
    short_hold_bars: int = 10  # expected holding in bars, for the carry in a short's size
    seed: int = 0
    # intraday rules (spec 6.5); `calendar` is set for profiles with intraday bars
    calendar: str | None = None
    eod_flat: bool = False
    skip_open_bars: int = 0
    rf_annual: np.ndarray | None = None  # per-bar annual T-bill rate (decimal), for `fred_dtb3`


@dataclass
class BacktestOutput:
    equity: pd.DataFrame  # ts, equity, benchmark_equity, drawdown
    trades: list[Trade]
    metrics: dict[str, float]
    benchmark_metrics: dict[str, float]
    comparison: dict[str, float]
    open_position: bool
    params: BacktestParams
    extras: dict[str, float] = field(default_factory=dict)
    in_position: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    traded_by_bar: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def trades_frame(self) -> pd.DataFrame:
        cols = [
            "entry_ts",
            "exit_ts",
            "side",
            "entry_px",
            "exit_px",
            "qty",
            "fees",
            "slippage",
            "pnl",
            "exit_reason",
        ]
        rows = [{c: getattr(t, c) for c in cols} for t in self.trades if t.exit_ts is not None]
        return pd.DataFrame(rows, columns=cols)


def _check_inputs(bars: pd.DataFrame, signals: pd.DataFrame) -> None:
    for c in ("open", "high", "low", "close"):
        if c not in bars.columns:
            raise ValueError(f"bars lack {c!r}")
    if not signals.index.equals(bars.index):
        raise ValueError("signals must be indexed like the bars")
    if not isinstance(bars.index, pd.DatetimeIndex) or bars.index.tz is None:
        raise ValueError("bars must be indexed by UTC-aware ts")


def run_backtest(
    bars: pd.DataFrame,
    signals: pd.DataFrame,
    costs: EquityCosts,
    params: BacktestParams,
    *,
    symbol: str,
    strategy_key: str,
    start: int = 0,
    end: int | None = None,
    short_ok: np.ndarray | None = None,
) -> BacktestOutput:
    """`short_ok` (one bool per bar of the full history, known at that bar's close) gates NEW
    shorts; a signal that fails it is shown but not sized (spec 6.6.1)."""
    _check_inputs(bars, signals)
    # ATR is computed on the full history, then the run is cut to [start, end): the window starts
    # flat but already has a warm ATR (needed for the out-of-sample slice).
    atr_full = _math.atr_wilder(bars, params.atr_n)[start:end]
    bars, signals = bars.iloc[start:end], signals.iloc[start:end]
    n = len(bars)
    if n < 2:
        raise ValueError("need at least 2 bars")
    o, h, lo, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    atr = atr_full
    sok = (
        np.ones(n, dtype=bool) if short_ok is None else np.asarray(short_ok, dtype=bool)[start:end]
    )
    action = signals["action"].to_numpy()
    idx = bars.index
    has_close = "close_ts" in bars.columns
    close_ts = pd.to_datetime(bars["close_ts"], utc=True) if has_close else None
    intra_bars = _is_intraday(idx, close_ts)
    intraday_rules = (
        params.calendar is not None
        and has_close
        and (params.eod_flat or params.skip_open_bars > 0 or intra_bars)
    )
    k = np.zeros(n, dtype=int)
    last = np.zeros(n, dtype=bool)
    gap = np.zeros(n, dtype=bool)
    sdate = None
    if intraday_rules:
        assert params.calendar is not None and close_ts is not None
        fl = clock.session_flags(params.calendar, pd.DatetimeIndex(idx), close_ts)
        k, last, sdate = fl["k"].to_numpy(), fl["last"].to_numpy(), fl["session_date"].to_numpy()
        prev_close = close_ts.shift(1).to_numpy()
        # a bar that does not start where the previous one ended, inside one session, is a gap
        gap[1:] = (k[1:] > 0) & (idx.to_numpy()[1:] != prev_close[1:])
    holding = has_close and (
        costs.has_holding_cost or (params.allow_short and costs.has_short_cost)
    )
    day_per_bar = 365.0 / params.periods_per_year  # daily bars: one trading day of carry per bar
    entry_hold = 0.0

    cash = params.initial_equity
    qty = 0.0
    side = 0  # +1 long, -1 short, 0 flat
    entry_raw = entry_px = entry_fee = 0.0
    entry_ts = idx[0]
    stop = target = 0.0
    desired = 0  # the strategy's state: +1 BUY, -1 SELL (shorts on), 0 flat
    locked = False
    locked_state = 0
    pending: tuple[int, float | None, float] | None = None  # (target side, target qty, atr)
    equity = np.empty(n)
    in_pos = np.zeros(n, dtype=bool)
    traded = 0.0
    traded_bar = np.zeros(n)
    trades: list[Trade] = []

    def close_position(i: int, raw_px: float, reason: str) -> None:
        nonlocal cash, qty, traded, entry_hold, side
        if side > 0:
            px = costs.sell_price(raw_px)
            fee = costs.fee(qty * px)
            cash += qty * px - fee
            gross = (px - entry_px) * qty
            slip = qty * (entry_px - entry_raw) + qty * (raw_px - px)
        else:  # buying back a short
            px = costs.buy_price(raw_px)
            fee = costs.fee(qty * px)
            cash -= qty * px + fee
            gross = (entry_px - px) * qty
            slip = qty * (entry_raw - entry_px) + qty * (px - raw_px)
        traded += qty * px
        traded_bar[i] += qty * px
        trades.append(
            Trade(
                symbol=symbol, strategy_key=strategy_key, entry_ts=entry_ts, entry_px=entry_px,
                exit_ts=idx[i], exit_px=px, side="LONG" if side > 0 else "SHORT", qty=qty,
                fees=entry_fee + fee + entry_hold, slippage=slip,
                pnl=gross - entry_fee - fee - entry_hold, exit_reason=reason,
            )
        )  # fmt: skip
        qty = 0.0
        side = 0
        entry_hold = 0.0

    for i in range(n):
        # 1) fill the decision taken at the close of bar i-1 at the open of bar i
        if pending is not None:
            t_side, want_qty, atr_sig = pending
            pending = None
            if gap[i]:
                pass  # a missing bar or halt: no fill (spec 6.5, intraday rules)
            else:
                if qty > 0.0 and side != t_side:
                    close_position(i, o[i], "signal")
                if t_side != 0 and qty == 0.0:
                    px = costs.buy_price(o[i]) if t_side > 0 else costs.sell_price(o[i])
                    afford = cash / (px * (1.0 + costs.fee_rate))
                    q = afford if want_qty is None else min(want_qty, afford)
                    if q > 0:
                        fee = costs.fee(q * px)
                        cash += (-1.0 if t_side > 0 else 1.0) * q * px - fee
                        traded += q * px
                        traded_bar[i] += q * px
                        qty, side = q, t_side
                        entry_raw, entry_px, entry_fee, entry_ts = o[i], px, fee, idx[i]
                        if params.apply_risk_overlay:
                            stop = o[i] - t_side * params.k_stop * atr_sig
                            target = o[i] + t_side * params.k_target * atr_sig
        # 2) overlay exits, checked on this bar's high/low (entry bar included); the stop wins
        if qty > 0.0 and params.apply_risk_overlay:
            held = side
            if side > 0:
                stopped, hit = lo[i] <= stop, h[i] >= target
                stop_fill = min(o[i], stop)
            else:
                stopped, hit = h[i] >= stop, lo[i] <= target
                stop_fill = max(o[i], stop)
            if stopped:
                close_position(i, stop_fill, "stop")
                locked, locked_state = not params.reenter_after_stop, held
            elif params.target_enabled and hit:
                close_position(i, target, "target")
                locked, locked_state = not params.reenter_after_stop, held
        # end of day: flat at the last bar of the session, market-on-close (spec 6.5)
        if qty > 0.0 and params.eod_flat and last[i]:
            close_position(i, c[i], "eod")
        if qty > 0.0 and holding:
            assert close_ts is not None
            bar_days = (
                (close_ts.iloc[i] - idx[i]).total_seconds() / 86400.0 if intra_bars else day_per_bar
            )
            hc = costs.holding_cost(
                idx[i].to_pydatetime(), close_ts.iloc[i].to_pydatetime(), qty, c[i], side, bar_days
            )
            cash -= hc
            entry_hold += hc
        equity[i] = cash + side * qty * c[i]
        in_pos[i] = qty > 0.0
        # 3) decide at the close of bar i (fills at the open of i+1)
        a = action[i]
        if a == "BUY":
            desired = 1
        elif a == "SELL":
            # a new short needs the eligibility screen; one already open keeps its state
            desired = -1 if params.allow_short and (side < 0 or bool(sok[i])) else 0
        elif params.hold_is_flat:
            desired = 0  # a tri-state strategy: HOLD is flat, not "no opinion"
        if locked and desired != locked_state:
            locked = False  # the state left the one that opened the stopped trade: lockout resets
        if i == n - 1:
            break
        # nothing opens at the close of a session that must end flat, nor on its noisiest first bars
        no_entry = (params.eod_flat and bool(last[i])) or (
            intraday_rules and k[i] < params.skip_open_bars
        )
        if side == desired:
            continue
        want: float | None = None
        sized = desired != 0 and not locked and not no_entry
        if sized and params.apply_risk_overlay:
            if np.isnan(atr[i]) or atr[i] <= 0:
                sized = False  # no ATR yet: no sized entry
            else:
                dist = params.k_stop * atr[i]
                if desired < 0:  # a short's size includes its expected carry (spec 6.6.1)
                    dist += (
                        c[i]
                        * costs.short_carry_annual(c[i])
                        / params.periods_per_year
                        * params.short_hold_bars
                    )
                want = min(params.risk_per_trade * c[i] / dist, params.max_position_pct)
                want = want * equity[i] / c[i]
        if sized:
            pending = (desired, want, float(atr[i]))
        elif side != 0:
            pending = (0, None, 0.0)  # leave the position; a new one opens on a later bar

    if qty > 0.0:
        trades.append(
            Trade(
                symbol=symbol, strategy_key=strategy_key, entry_ts=entry_ts, entry_px=entry_px,
                exit_ts=None, exit_px=None, side="LONG" if side > 0 else "SHORT", qty=qty,
                fees=entry_fee + entry_hold,
                slippage=qty * abs(entry_px - entry_raw), pnl=None, exit_reason=None,
            )
        )  # fmt: skip

    bench_eq, bench_traded = _buy_and_hold(o, c, costs, params.initial_equity)
    closed = [t for t in trades if t.exit_ts is not None]
    # intraday returns are first combined into daily returns (spec 6.5, Metrics)
    m_eq, m_bench = equity, bench_eq
    rf = params.rf_annual[start:end] if params.rf_annual is not None else None
    if intraday_rules and sdate is not None:
        last_of_day = np.concatenate([sdate[1:] != sdate[:-1], [True]])
        m_eq, m_bench = equity[last_of_day], bench_eq[last_of_day]
        rf = rf[last_of_day] if rf is not None else None
    m = compute_metrics(
        m_eq, params.initial_equity, params.periods_per_year,
        trade_pnls=[t.pnl for t in closed if t.pnl is not None], in_position=in_pos, traded_notional=traded,
        rf_annual=rf,
    )  # fmt: skip
    bm = compute_metrics(
        m_bench, params.initial_equity, params.periods_per_year,
        trade_pnls=[], in_position=np.ones(n, dtype=bool), traded_notional=bench_traded,
        rf_annual=rf,
    )  # fmt: skip
    dd = equity / np.maximum.accumulate(np.concatenate([[params.initial_equity], equity]))[1:] - 1.0
    eq = pd.DataFrame({"ts": idx, "equity": equity, "benchmark_equity": bench_eq, "drawdown": dd})
    return BacktestOutput(
        equity=eq, trades=trades, metrics=m, benchmark_metrics=bm,
        comparison=excess_vs_benchmark(m, bm), open_position=qty > 0.0, params=params, in_position=in_pos, traded_by_bar=traded_bar,
    )  # fmt: skip


def _buy_and_hold(
    o: np.ndarray, c: np.ndarray, costs: EquityCosts, e0: float
) -> tuple[np.ndarray, float]:
    """Buy at the first bar's open (paying fee and slippage), hold, mark at each close."""
    px = costs.buy_price(o[0])
    q = e0 / (px * (1.0 + costs.fee_rate))
    cash = e0 - q * px - costs.fee(q * px)
    return cash + q * c, q * px
