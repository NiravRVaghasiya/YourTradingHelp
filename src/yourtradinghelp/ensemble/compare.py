"""`yth regime compare` (spec 6.4, promotion rule; D12).

For each symbol of the profile the ensemble is replayed bar by bar under each detector (rules and
HMM): the same votes, the same combiner (`ensemble.method`), only the regime label differs, so the
affinities and weights move with the detector. The ensemble's actions are then backtested with
the full L6 overlay. The choice uses the VALIDATION slice only (bars before the stored split date,
D12): the HMM becomes the default only if its mean Sharpe across the symbols beats the rules' and
its worst max drawdown is no worse. Otherwise the rules stay the default.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from yourtradinghelp.backtest.costs import get_cost_model
from yourtradinghelp.backtest.engine import BacktestParams, run_backtest
from yourtradinghelp.backtest.walkforward import propose_split_date, split_index
from yourtradinghelp.ensemble.combiner import combine_at, votes_from_signals
from yourtradinghelp.ensemble.regime import detect_regime
from yourtradinghelp.ensemble.regime_hmm import detect_regime_hmm


@dataclass
class CompareResult:
    rows: list[dict[str, Any]] = field(default_factory=list)
    winner: str = "rules"
    reason: str = ""


def ensemble_frame(
    votes: list[Any], regime: pd.Series, ens: dict[str, Any], start: int
) -> pd.DataFrame:
    n = len(regime)
    act = np.array(["HOLD"] * n, dtype=object)
    conf = np.zeros(n)
    for i in range(start, n):
        c = combine_at(
            votes, regime.iloc[i], i, method=str(ens.get("method", "perf_weighted")),
            theta=float(ens.get("theta", 0.25)), tau=float(ens.get("tau", 0.5)),
            group_corr=float(ens.get("group_corr", 0.7)), group_cap=float(ens.get("group_cap", 0.25)),
            perf_lookback=int(ens.get("perf_lookback", 126)),
        )  # fmt: skip
        act[i], conf[i] = c.action, c.confidence
    return pd.DataFrame({"action": act, "confidence": conf}, index=regime.index)


def compare_symbol(
    store: Any, cfg: Any, profile: Any, symbol: str, bars: pd.DataFrame
) -> dict[str, Any] | None:
    from yourtradinghelp.backtest.runner import params_from_config
    from yourtradinghelp.data.indicator_context import build_context
    from yourtradinghelp.scan import latest_signal_frame, strategy_perf
    from yourtradinghelp.strategies.registry import get_strategy

    bt = cfg.backtest
    start = bt.min_train_bars
    if len(bars) < start + 2 * bt.test_block:
        return None
    stored = store.get_split(profile.id, symbol, "ensemble")
    split = stored or propose_split_date(pd.DatetimeIndex(bars.index), bt.validation_fraction)
    if stored is None:  # stored once per (profile, symbol, "ensemble"), never moves (D12)
        store.write_split_once(profile.id, symbol, "ensemble", split, bt.validation_fraction)
    end = split_index(pd.DatetimeIndex(bars.index), split)
    if end - start < 60:
        return None
    ictx = build_context(store, cfg, profile, symbol, bars)
    votes = []
    for key in profile.strategies:
        s = get_strategy(key)
        if s.is_trainable() or len(bars) < s.warmup() + 1:
            continue  # shortcut: trainable voters are left out of the replay (cost), see deviations
        sig = latest_signal_frame(s, bars, ictx)
        votes.append(
            votes_from_signals(
                s.key,
                sig,
                s.regime_affinity,
                perf=strategy_perf(bars, sig, cfg, profile, s),
                long_flat=not s.short_capable,
            )
        )
    if not votes:
        return None
    hmm_cfg = cfg.regime.get("hmm", {}) if isinstance(cfg.regime, dict) else {}
    regimes = {
        "rules": detect_regime(bars),
        "hmm": detect_regime_hmm(
            bars, states=int(hmm_cfg.get("states", 4)), refit_every=int(hmm_cfg.get("refit_every", 63)),
            switch_prob=float(hmm_cfg.get("switch_prob", 0.6)), confirm_bars=int(hmm_cfg.get("confirm_bars", 2)),
        )[0],
    }  # fmt: skip
    costs = get_cost_model(profile.cost_model, cfg.costs, symbol=symbol, shorts=cfg.shorts)
    base: BacktestParams = params_from_config(cfg, profile, get_strategy(profile.strategies[0]))
    params = BacktestParams(**{**base.__dict__, "target_enabled": True, "allow_short": False})
    out: dict[str, Any] = {"symbol": symbol, "split_date": str(split), "bars": end - start}
    for name, reg in regimes.items():
        sig = ensemble_frame(votes, reg, cfg.ensemble, start)
        r = run_backtest(
            bars,
            sig,
            costs,
            params,
            symbol=symbol,
            strategy_key=f"ensemble/{name}",
            start=start,
            end=end,
        )
        out[name] = {
            "sharpe": float(r.metrics["sharpe"]),
            "max_drawdown": float(r.metrics["max_drawdown"]),
            "n_trades": int(r.metrics["n_trades"]),
            "share_by_regime": {
                k: float(v) for k, v in reg.iloc[start:end].value_counts(normalize=True).items()
            },
        }
    return out


def promote(rows: list[dict[str, Any]]) -> tuple[str, str]:
    if not rows:
        return "rules", "no symbol had enough validation bars; the rules stay the default"
    sr = float(np.mean([r["rules"]["sharpe"] for r in rows]))
    sh = float(np.mean([r["hmm"]["sharpe"] for r in rows]))
    dr = min(r["rules"]["max_drawdown"] for r in rows)
    dh = min(r["hmm"]["max_drawdown"] for r in rows)
    if sh > sr and dh >= dr:
        return (
            "hmm",
            f"HMM mean Sharpe {sh:.2f} > rules {sr:.2f} and worst drawdown {dh:.1%} >= {dr:.1%}",
        )
    why = []
    if sh <= sr:
        why.append(f"HMM mean Sharpe {sh:.2f} does not beat rules {sr:.2f}")
    if dh < dr:
        why.append(f"HMM worst drawdown {dh:.1%} is worse than rules {dr:.1%}")
    return "rules", "; ".join(why) + "; the rules stay the default, the HMM is a second opinion"


def regime_compare(store: Any, cfg: Any, profile: Any) -> CompareResult:
    res = CompareResult()
    sources = [s for s in (cfg.data.primary, cfg.data.fallback) if s]
    for sym in profile.watchlist or cfg.watchlist:
        bars = store.read_bars(sym, profile.timeframe, sources=sources, final_only=True)
        if bars.empty:
            continue
        row = compare_symbol(store, cfg, profile, sym, bars)
        if row is not None:
            res.rows.append(row)
    res.winner, res.reason = promote(res.rows)
    return res
