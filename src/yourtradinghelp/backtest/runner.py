"""Run one strategy on one symbol from the store and persist the result (spec 6.5, section 7).

With enough history (`min_train_bars` + two test blocks) the run is walk-forward: a `full` run
from the first test block, plus the `validation` and `oos` slices cut at the stored `split_date`
(D12). `--start/--end` or too little history give a single `full` run over the window.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from yourtradinghelp.backtest.costs import get_cost_model
from yourtradinghelp.backtest.engine import BacktestOutput, BacktestParams, run_backtest
from yourtradinghelp.backtest.walkforward import SliceResult, propose_split_date, run_walkforward
from yourtradinghelp.core.config import Config, Instrument
from yourtradinghelp.core.ids import code_version, frame_hash, stable_hash
from yourtradinghelp.core.schemas import BacktestResult
from yourtradinghelp.data.indicator_context import build_context
from yourtradinghelp.data.store import Store
from yourtradinghelp.profiles.model import Profile, for_instrument
from yourtradinghelp.risk.shorts import short_eligible
from yourtradinghelp.strategies.base import Strategy, run_strategy


class NoDataError(RuntimeError):
    """The store has no usable bars for the request."""


@dataclass
class RunResult:
    result: BacktestResult
    output: BacktestOutput
    split_date: date | None
    slice: str
    warnings: list[str] = field(default_factory=list)
    oos_consumed: bool = False


def risk_free_array(store: Store, bars: pd.DataFrame) -> np.ndarray:
    """Annual T-bill rate (decimal, FRED `DTB3`) visible at each bar's close (spec 6.5)."""
    s = store.query_df(
        "SELECT available_from, value FROM context_series WHERE series_id='DTB3' ORDER BY available_from"
    )
    if s.empty:
        raise NoDataError(
            "risk_free is fred_dtb3 but no DTB3 series is stored; run: yth fetch-context "
            "(needs FRED_API_KEY and context.fred.enabled)"
        )
    right = pd.DataFrame(
        {
            "af": pd.to_datetime(s["available_from"], utc=True).astype("datetime64[ns, UTC]"),
            "v": s["value"] / 100.0,
        }
    )
    left = pd.DataFrame(
        {
            "c": pd.to_datetime(bars["close_ts"], utc=True).astype("datetime64[ns, UTC]"),
            "p": np.arange(len(bars)),
        }
    )
    m = pd.merge_asof(left.sort_values("c"), right, left_on="c", right_on="af").sort_values("p")
    return m["v"].fillna(0.0).to_numpy()  # before the first published rate: 0


def params_from_config(
    cfg: Config, profile: Profile, strategy: Strategy, rf_annual: np.ndarray | None = None
) -> BacktestParams:
    risk = cfg.risk
    return BacktestParams(
        apply_risk_overlay=cfg.backtest.apply_risk_overlay,
        reenter_after_stop=cfg.backtest.reenter_after_stop,
        target_enabled=not strategy.holds_by_rule,
        risk_per_trade=profile.risk_per_trade or risk.risk_per_trade,
        k_stop=risk.k_stop,
        k_target=risk.k_target,
        max_position_pct=risk.max_position_pct,
        periods_per_year=profile.periods_per_year,
        rf_annual=rf_annual,
        allow_short=strategy.short_capable and (profile.allow_short or cfg.backtest.allow_short),
        hold_is_flat=strategy.short_capable,
        calendar=profile.calendar if profile.timeframe not in ("1d", "1w", "1M") else None,
        eod_flat=profile.eod_flat or strategy.eod_flat,
        skip_open_bars=(
            (
                profile.skip_open_bars
                if profile.skip_open_bars is not None
                else cfg.backtest.skip_open_bars
            )
            if profile.intraday
            else 0
        ),
    )


def _oos_consumed(
    store: Store,
    profile: Profile,
    symbol: str,
    strategy: Strategy,
    cfg_hash: str,
    first: date,
    last: date,
) -> bool:
    """True when an OOS run of this family was already reported under a different config hash
    over an overlapping date range (spec 6.5, "OOS consumed")."""
    df = store.query_df(
        'SELECT strategy_key, config_hash, "start" AS s, "end" AS e FROM backtest_runs '
        "WHERE profile_id=? AND symbol=? AND slice='oos' AND config_hash<>?",
        [profile.id, symbol, cfg_hash],
    )
    from yourtradinghelp.strategies.registry import get_strategy

    for r in df.itertuples():
        try:
            fam = get_strategy(str(r.strategy_key)).family
        except Exception:  # an old key whose strategy was removed: ignore
            continue
        if (
            fam == strategy.family
            and pd.Timestamp(str(r.s)).date() <= last
            and pd.Timestamp(str(r.e)).date() >= first
        ):
            return True
    return False


def run_symbol(
    store: Store,
    cfg: Config,
    profile: Profile,
    strategy: Strategy,
    symbol: str,
    *,
    start: date | None = None,
    end: date | None = None,
    persist: bool = True,
    instrument: Instrument | None = None,
) -> dict[str, RunResult]:
    profile = for_instrument(profile, instrument)
    tf = profile.timeframe
    sources = [s for s in (cfg.data.primary, cfg.data.fallback) if s]
    bars = store.read_bars(
        symbol, tf, sources=sources, final_only=True, adjusted=cfg.data.use_adjusted
    )
    if bars.empty:
        hint = (
            "the download found none: check the symbol and the connection"
            if cfg.data.auto_fetch
            else f"run: yth fetch --symbols {symbol} --timeframe {tf}"
        )
        raise NoDataError(f"no {tf} bars for {symbol}; {hint}")
    warnings: list[str] = []
    if profile.asset_class == "fx" and instrument is not None and instrument.currency != "USD":
        # FX P&L stays in the quote currency (deviation 129): a pair not quoted in the account
        # currency would need a conversion series that does not exist, so it is refused, not guessed.
        raise NoDataError(
            f"{symbol} is quoted in {instrument.currency}; only USD-quoted pairs are supported "
            "(P&L is kept in the quote currency, deviation 129)"
        )
    used = str(bars["source"].iloc[0])
    if used not in sources:
        warnings.append(f"bars come from source {used!r}, not data.primary/fallback")
    costs = get_cost_model(
        profile.cost_model, cfg.costs, instrument, symbol=symbol, shorts=cfg.shorts
    )
    short_ok = short_eligible(bars, profile.asset_class, cfg.shorts, symbol)
    rf = risk_free_array(store, bars) if cfg.backtest.risk_free == "fred_dtb3" else None
    params = params_from_config(cfg, profile, strategy, rf)
    ictx = build_context(store, cfg, profile, symbol, bars, instrument=instrument)
    bt = cfg.backtest
    session_dates: np.ndarray | None = None
    n_units = len(bars)  # blocks count bars (daily profiles) or sessions (intraday profiles)
    if profile.intraday and "close_ts" in bars.columns:
        from yourtradinghelp.core import clock

        fl = clock.session_flags(
            profile.calendar,
            pd.DatetimeIndex(bars.index),
            pd.to_datetime(bars["close_ts"], utc=True),
        )
        session_dates = fl["session_date"].to_numpy()
        n_units = int(len(np.unique(session_dates)))
    walk = (
        start is None
        and end is None
        and (not profile.intraday or session_dates is not None)
        and n_units >= bt.min_train_bars + 2 * bt.test_block
    )
    if strategy.is_trainable():
        if not walk:
            raise NoDataError(
                f"{strategy.key} is trained walk-forward and needs at least {bt.min_train_bars + 2 * bt.test_block} bars (sessions, for intraday profiles) and no --start/--end"
            )
        if hasattr(strategy, "artifact_dir"):  # models/lgbm/{symbol}/{train_end}.txt (spec 6.3.1)
            strategy.artifact_dir = store.data_dir.parent / "models" / "lgbm" / symbol

    split: date | None = None
    outs: dict[str, tuple[BacktestOutput, int, int]] = {}
    if walk:
        stored = store.get_split(profile.id, symbol, strategy.family)
        split = (
            pd.Timestamp(stored).date()
            if stored is not None
            else propose_split_date(pd.DatetimeIndex(bars.index), bt.validation_fraction)
        )
        wf = run_walkforward(
            bars,
            strategy,
            costs,
            params,
            symbol=symbol,
            min_train=bt.min_train_bars,
            test_block=bt.test_block,
            split_date=split,
            ctx=ictx,
            short_ok=short_ok,
            session_dates=session_dates,
        )
        sl: dict[str, SliceResult] = wf.slices
        outs = {k: (v.output, v.start, v.end) for k, v in sl.items()}
        if "oos" not in outs:
            warnings.append("the split leaves no out-of-sample bars yet")
    else:
        sig = run_strategy(strategy, bars, ictx)

        lo = pd.Timestamp(start, tz="UTC") if start else bars.index[0]
        hi = (
            pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
            if end
            else bars.index[-1] + pd.Timedelta(days=1)
        )
        win = (bars.index >= lo) & (bars.index < hi)
        a = int(np.argmax(win)) if win.any() else 0
        b = a + int(win.sum())
        if b - a < max(strategy.warmup() + 1, 30):
            raise NoDataError(
                f"{symbol}: only {b - a} bars in the window; need more than the warmup"
            )
        outs = {
            "full": (
                run_backtest(
                    bars,
                    sig,
                    costs,
                    params,
                    symbol=symbol,
                    strategy_key=strategy.key,
                    start=a,
                    end=b,
                    short_ok=short_ok,
                ),
                a,
                b,
            )
        }
        if start is None and end is None:
            warnings.append(
                f"only {n_units} sessions of {tf} bars: too few for walk-forward blocks counted in days; showing one full-history run"
                if profile.intraday
                else f"{len(bars)} bars is too few for walk-forward; showing one full-history run"
            )
    span_days = (bars.index[-1] - bars.index[0]).days
    if profile.intraday and span_days < 365:
        warnings.append(
            f"insufficient evidence: {span_days} days of {tf} bars (intraday backtests under 1 year, spec 6.2.8)"
        )
    elif len(bars) < 252 * 2 and not profile.intraday:
        warnings.append(f"only {len(bars)} bars: results are weak evidence")

    cfg_hash, ver = cfg.hash(), code_version()
    results: dict[str, RunResult] = {}
    for label, (out, a, b) in outs.items():
        win_bars = bars.iloc[a:b]
        first, last = win_bars.index[0].date(), win_bars.index[-1].date()
        consumed = label == "oos" and _oos_consumed(
            store, profile, symbol, strategy, cfg_hash, first, last
        )
        bars_h = frame_hash(win_bars[["open", "high", "low", "close", "volume"]])
        rid = stable_hash(
            "run",
            label,
            profile.id,
            symbol,
            strategy.key,
            first,
            last,
            cfg_hash,
            ver,
            params.seed,
            bars_h,
        )
        run_params = {
            "strategy": strategy.p.model_dump(),
            "overlay": params.apply_risk_overlay,
            "reenter_after_stop": params.reenter_after_stop,
            "oos_consumed": consumed,
        }
        res = BacktestResult(
            run_id=rid, symbol=symbol, strategy_key=strategy.key, profile_id=profile.id, start=first, end=last,
            metrics=out.metrics | out.comparison, benchmark_metrics=out.benchmark_metrics,
            equity_curve_ref=f"equity_curves:{rid}", n_trades=int(out.metrics["n_trades"]),
            params=run_params, code_version=ver, config_hash=cfg_hash, seed=params.seed,
        )  # fmt: skip
        w = list(warnings) + (
            ["OOS consumed: the out-of-sample slice was already reported under another config"]
            if consumed
            else []
        )
        results[label] = RunResult(res, out, split, label, w, consumed)
        if persist:
            if walk and split is not None and label == "full":
                store.write_split_once(
                    profile.id, symbol, strategy.family, split, bt.validation_fraction
                )
            store.save_backtest(
                {
                    "run_id": rid,
                    "profile_id": profile.id,
                    "symbol": symbol,
                    "strategy_key": strategy.key,
                    "start": first,
                    "end": last,
                    "params": run_params,
                    "costs": costs.describe(),
                    "metrics": res.metrics,
                    "benchmark": out.benchmark_metrics,
                    "n_trades": res.n_trades,
                    "code_version": ver,
                    "config_hash": cfg_hash,
                    "seed": params.seed,
                    "slice": label,
                    "split_date": split,
                },  # fmt: skip
                out.trades_frame(),
                out.equity,
            )
    return results


def stored_run(store: Store, run_id: str) -> dict[str, Any] | None:
    """A persisted run with its metrics, trades and equity curve (used by the API)."""
    df = store.query_df("SELECT * FROM backtest_runs WHERE run_id=?", [run_id])
    if df.empty:
        return None
    row: dict[str, Any] = {str(k): v for k, v in df.iloc[0].to_dict().items()}
    for k in ("params", "costs", "metrics", "benchmark"):
        row[k] = json.loads(row[k]) if isinstance(row[k], str) else row[k]
    row["start"], row["end"] = str(row["start"])[:10], str(row["end"])[:10]
    row["split_date"] = None if pd.isna(row["split_date"]) else str(row["split_date"])[:10]
    row["created_at"] = str(row["created_at"])
    trades = store.query_df(
        "SELECT * FROM backtest_trades WHERE run_id=? ORDER BY entry_ts", [run_id]
    )
    eq = store.query_df(
        "SELECT ts, equity, benchmark_equity, drawdown FROM equity_curves WHERE run_id=? ORDER BY ts",
        [run_id],
    )
    row["trades"] = json.loads(
        trades.drop(columns=["run_id"]).to_json(orient="records", date_format="iso")
    )
    row["equity_curve"] = json.loads(eq.to_json(orient="records", date_format="iso"))
    return row
