"""Scan pipeline for one profile (spec 3.1, steps 2-4 and 7; sizing, briefs and alerts are Week 3).

For every symbol: read the final, completed bars visible at `now` (visibility rule, spec 6.1),
compute each strategy's signal for the latest bar, detect the regime, combine the votes into an
ensemble signal and persist everything under a deterministic `scan_id = hash(profile, bar
close_ts)`. A repeated trigger, a catch-up rerun and a manual scan of the same bar reuse the
`scans` row and upsert its signals.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from yourtradinghelp.alerts.rule import alert_reason
from yourtradinghelp.backtest.costs import get_cost_model
from yourtradinghelp.backtest.engine import run_backtest
from yourtradinghelp.backtest.runner import params_from_config
from yourtradinghelp.core import clock
from yourtradinghelp.core.config import Config, ConfigError
from yourtradinghelp.core.ids import code_version, frame_hash, stable_hash
from yourtradinghelp.core.ids import scan_id as make_scan_id
from yourtradinghelp.core.schemas import EnsembleSignal
from yourtradinghelp.data.indicator_context import build_context
from yourtradinghelp.data.store import Store
from yourtradinghelp.ensemble.combiner import combine_at, rolling_sharpe, votes_from_signals
from yourtradinghelp.ensemble.regime import detect_regime
from yourtradinghelp.features import _math
from yourtradinghelp.features.base import IndicatorContext
from yourtradinghelp.features.pipeline import FeatureStore
from yourtradinghelp.profiles.model import Profile
from yourtradinghelp.risk.sizing import scale_to_gross, size_position
from yourtradinghelp.strategies.base import Strategy, check_output, to_signals
from yourtradinghelp.strategies.registry import get_strategy

log = logging.getLogger(__name__)
MIN_BARS = 300
Progress = Callable[[float, str], None]


@dataclass
class ScanResult:
    scan_id: str
    profile_id: str
    bar_close_ts: datetime
    signals: list[EnsembleSignal] = field(default_factory=list)
    changes: list[dict[str, Any]] = field(default_factory=list)
    alerts: list[dict[str, Any]] = field(default_factory=list)  # alert rule hits (spec 6.7)
    gross_scale: float = 1.0
    skipped: dict[str, str] = field(default_factory=dict)
    baseline: bool = False
    status: str = "done"


def check_profile_strategies(profile: Profile, strategies: list[Strategy]) -> None:
    """A profile may only list strategies designed for its style and asset class (spec 6.9)."""
    for s in strategies:
        if profile.style not in s.styles or profile.asset_class not in s.asset_classes:
            raise ConfigError(
                f"profile {profile.id}: strategy {s.key} does not support {profile.style}/{profile.asset_class}"
            )


def latest_signal_frame(
    strategy: Strategy, bars: pd.DataFrame, ctx: IndicatorContext | None = None
) -> pd.DataFrame:
    """Signals for all bars; a trainable strategy is fitted once on bars up to the purge gap."""
    frame = FeatureStore(bars, ctx).frame(strategy.required_features())
    if strategy.is_trainable():
        strategy.fit(frame.iloc[: len(frame) - int(getattr(strategy, "purge", 0))])
    out = strategy.generate(frame)
    check_output(strategy, frame, out)
    return out


def strategy_perf(
    bars: pd.DataFrame, signals: pd.DataFrame, cfg: Config, profile: Profile, strategy: Strategy
) -> pd.Series | None:
    """Rolling out-of-sample Sharpe of a strategy, from its own engine run after `min_train_bars`.

    shortcut: trainable strategies get no perf history in a scan (cold start, uniform weight)
    because replaying every retrain per scan is slow; the Week 3 backtest cache will provide it.
    """
    start = cfg.backtest.min_train_bars
    if strategy.is_trainable() or len(bars) < start + 30:
        return None
    out = run_backtest(
        bars, signals, get_cost_model(profile.cost_model, cfg.costs), params_from_config(cfg, profile, strategy),
        symbol="perf", strategy_key=strategy.key, start=start,
    )  # fmt: skip
    eq = out.equity["equity"].to_numpy()
    r = pd.Series(np.concatenate([[np.nan], eq[1:] / eq[:-1] - 1.0]), index=bars.index[start:])
    full = r.reindex(bars.index)
    return rolling_sharpe(full, int(cfg.ensemble.get("perf_lookback", 126)))


def load_visible(
    store: Store, cfg: Config, profile: Profile, symbols: list[str], now: datetime
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Final, completed bars visible at `now` per symbol (spec 6.1) and the reasons for skips."""
    sources = [s for s in (cfg.data.primary, cfg.data.fallback) if s]
    loaded: dict[str, pd.DataFrame] = {}
    skipped: dict[str, str] = {}
    for sym in symbols:
        bars = store.read_bars(
            sym, profile.timeframe, sources=sources, decision_time=now,
            latency_s=cfg.data.latency_s, final_only=True, adjusted=cfg.data.use_adjusted,
        )  # fmt: skip
        if len(bars) < MIN_BARS:
            skipped[sym] = f"only {len(bars)} final bars, need {MIN_BARS}; " + (
                "the download gave too little history: check the symbol and the connection"
                if cfg.data.auto_fetch
                else f"run: yth fetch --symbols {sym}"
            )
        else:
            loaded[sym] = bars
    return loaded, skipped


def planned_scan_id(
    store: Store, cfg: Config, profile: Profile, symbols: list[str], now: datetime
) -> tuple[str, datetime] | None:
    """The deterministic id a scan started at `now` would get (None when no symbol has data)."""
    loaded, _ = load_visible(store, cfg, profile, symbols, now)
    if not loaded:
        return None
    close = max(b["close_ts"].iloc[-1] for b in loaded.values()).to_pydatetime()
    return make_scan_id(profile.id, close), close


def run_scan(
    store: Store,
    cfg: Config,
    profile: Profile,
    *,
    symbols: list[str] | None = None,
    now: datetime | None = None,
    priors: dict[str, float] | None = None,
    progress: Progress | None = None,
) -> ScanResult:
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        raise ValueError("naive now")
    syms = symbols or profile.watchlist or cfg.watchlist
    strategies = [get_strategy(k) for k in profile.strategies]
    check_profile_strategies(profile, strategies)
    ens = cfg.ensemble
    method = str(ens.get("method", "perf_weighted"))
    prior = priors or {}
    say = progress or (lambda _f, _s: None)

    loaded, skipped = load_visible(store, cfg, profile, syms, now)
    if not loaded:
        raise ValueError(
            "no symbol has enough final bars: " + "; ".join(f"{k}: {v}" for k, v in skipped.items())
        )
    bar_close = max(b["close_ts"].iloc[-1] for b in loaded.values()).to_pydatetime()
    sid = make_scan_id(profile.id, bar_close)
    ver, chash = code_version(), cfg.hash()
    bars_hash = stable_hash(
        *[
            f"{s}:{frame_hash(b[['open', 'high', 'low', 'close', 'volume']].tail(60))}"
            for s, b in sorted(loaded.items())
        ]
    )
    first_ever = store.query_one(
        "SELECT count(*) FROM ensemble_signals WHERE profile_id=?", [profile.id]
    )
    baseline = first_ever is not None and first_ever[0] == 0
    store.upsert_scan(
        sid,
        profile.id,
        bar_close,
        status="running",
        symbols=",".join(sorted(loaded)),
        code_version=ver,
        config_hash=chash,
        bars_hash=bars_hash,
    )
    result = ScanResult(sid, profile.id, bar_close, skipped=skipped, baseline=baseline)
    try:
        for n, (sym, bars) in enumerate(sorted(loaded.items())):
            say(n / len(loaded), f"scan {sym}")
            votes, vote_signals = [], []
            ictx = build_context(store, cfg, profile, sym, bars, decision_time=pd.Timestamp(now))
            for s in strategies:
                if len(bars) < s.warmup() + 1:
                    skipped[f"{sym}/{s.key}"] = "not enough bars for warmup"
                    continue
                sig = latest_signal_frame(s, bars, ictx)
                votes.append(
                    votes_from_signals(
                        s.key,
                        sig,
                        s.regime_affinity,
                        prior.get(s.id, 1.0),
                        perf=strategy_perf(bars, sig, cfg, profile, s),
                        long_flat=not s.short_capable,
                    )
                )
                vote_signals += to_signals(
                    sig,
                    s,
                    symbol=sym,
                    profile_id=profile.id,
                    close_ts=bars["close_ts"],
                    last_only=True,
                )
            if not votes:
                skipped[sym] = "no strategy had enough bars"
                continue
            regime = detect_regime(bars)
            i = len(bars) - 1
            c = combine_at(
                votes, regime.iloc[i], i, method=method, theta=float(ens.get("theta", 0.25)), tau=float(ens.get("tau", 0.5)),
                group_corr=float(ens.get("group_corr", 0.7)), group_cap=float(ens.get("group_cap", 0.25)), perf_lookback=int(ens.get("perf_lookback", 126)),
            )  # fmt: skip
            es = EnsembleSignal(
                symbol=sym, ts=bars["close_ts"].iloc[-1].to_pydatetime(), timeframe=profile.timeframe, profile_id=profile.id,
                action=c.action, score=c.score, confidence=c.confidence, regime=regime.iloc[i], votes=vote_signals, weights=c.weights,
            )  # fmt: skip
            atr = _math.atr_wilder(bars, 14)[-1]
            es.sizing = size_position(
                es.action, float(bars["close"].iloc[-1]), float(atr), es.regime, es.confidence,
                cfg.risk, allow_short=profile.allow_short, risk_per_trade=profile.risk_per_trade,
            )  # fmt: skip
            prev = store.previous_ensemble(profile.id, sym, es.ts)
            prev_action, prev_conf = prev if prev else (None, None)
            if prev_action is not None and prev_action != es.action and not baseline:
                result.changes.append(
                    {
                        "symbol": sym,
                        "from": prev_action,
                        "to": es.action,
                        "confidence": es.confidence,
                    }
                )
            reason = alert_reason(prev_action, prev_conf, es.action, es.confidence)
            if reason is not None and not baseline:
                result.alerts.append(
                    {"symbol": sym, "reason": reason, "from": prev_action, "to": es.action, "confidence": es.confidence}
                )  # fmt: skip
            store.upsert_signals(sid, vote_signals)
            result.signals.append(es)
        # gross exposure <= max_gross across the watchlist, scaled pro rata (spec 6.6)
        result.gross_scale = scale_to_gross(result.signals, cfg.portfolio.max_gross)
        for es in result.signals:
            store.upsert_ensemble(sid, [es])
        store.upsert_scan(
            sid,
            profile.id,
            bar_close,
            status="done",
            finished_at=datetime.now(UTC),
            symbols=",".join(sorted(loaded)),
            code_version=ver,
            config_hash=chash,
            bars_hash=bars_hash,
        )
    except Exception:
        store.upsert_scan(
            sid,
            profile.id,
            bar_close,
            status="failed",
            finished_at=datetime.now(UTC),
            code_version=ver,
            config_hash=chash,
            bars_hash=bars_hash,
        )
        result.status = "failed"
        raise
    say(1.0, "scan done")
    return result


def _instant(profile: Profile, cfg: Config, close: datetime) -> datetime:
    inst = clock.scan_instant(close, profile.timeframe, cfg.schedule, cfg.data)
    if cfg.schedule.scan_time and profile.timeframe == "1d":
        # optional override, read in `timezone` and turned into a UTC instant per day
        hh, mm = (int(x) for x in cfg.schedule.scan_time.split(":"))
        tz = ZoneInfo(cfg.schedule.timezone)
        inst = datetime.combine(close.astimezone(tz).date(), time(hh, mm), tzinfo=tz).astimezone(
            UTC
        )
    return inst


def scan_instants_between(
    profile: Profile, cfg: Config, start: datetime, end: datetime
) -> list[tuple[datetime, datetime]]:
    """(close_ts, scan instant) of every bar of the profile whose scan instant lies in
    (start, end], oldest first, both UTC (spec 3.1). Works for daily, 4h and intraday bars:
    the bars come from the session calendar's grid, so FX 4h bars end on the 17:00 New York
    grid and equity 5-minute bars stop at the close (half days included)."""
    if profile.timeframe in ("1w", "1M"):
        raise NotImplementedError("scheduling for weekly and monthly profiles is not built")
    out: set[tuple[datetime, datetime]] = set()
    d = start.astimezone(UTC).date() - timedelta(days=2)  # a session can straddle midnight UTC
    last = end.astimezone(UTC).date() + timedelta(days=1)
    while d <= last:
        closes: list[datetime] = []
        if profile.timeframe == "1d":
            if clock.is_session_day(profile.calendar, d):
                closes = [clock.daily_bounds(profile.calendar, d)[1]]
        else:
            grid = clock.bar_grid(profile.calendar, d, d, profile.timeframe)
            closes = [c.to_pydatetime() for c in grid["close_ts"]]
        for close in closes:
            inst = _instant(profile, cfg, close)
            if start < inst <= end:
                out.add((close, inst))
        d += timedelta(days=1)
    return sorted(out)


def next_scan_instants(
    profile: Profile, cfg: Config, now: datetime, count: int = 3
) -> list[tuple[datetime, datetime]]:
    """(close_ts, scan instant) for the next `count` bars of a profile after `now`, both UTC."""
    out: list[tuple[datetime, datetime]] = []
    start = now
    span = timedelta(days=5 if profile.timeframe == "1d" else 2)
    for _ in range(40):
        out += scan_instants_between(profile, cfg, start, start + span)
        if len(out) >= count:
            break
        start += span
    return out[:count]


def local_text(ts: datetime, tz: str) -> str:
    return ts.astimezone(ZoneInfo(tz)).strftime("%Y-%m-%d %H:%M %Z")
