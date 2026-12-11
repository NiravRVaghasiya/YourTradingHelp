"""Scan -> briefs -> alerts for one profile (spec 3.1 steps 5-7).

The scan itself (`run_scan`) knows nothing about agents. This module adds, per profile:
  * briefs for the symbols of the scan, in the order alert-worthy first, then confidence, up to
    `llm.max_briefs_per_scan` and the profile's share of `llm.max_briefs_per_day`; symbols beyond
    the caps get the template brief marked `budget_limited` (spec 6.8.3);
  * Macro & Regime once per scan, cached and stored in `macro_snapshots`;
  * alerts for every alert-rule hit, with the brief headline (spec 6.7), deduped by the dispatcher.
Agents and alerts never change a signal, a size or an action.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pandas as pd

from yourtradinghelp.agents.audit import audit_voters
from yourtradinghelp.agents.briefs import load_macro, save_brief, save_macro
from yourtradinghelp.agents.context import AgentContext, build_context, macro_inputs
from yourtradinghelp.agents.graph import BriefGraph, BriefResult
from yourtradinghelp.agents.llm.routing import LLMRouter
from yourtradinghelp.agents.market import market_slice
from yourtradinghelp.agents.router import route
from yourtradinghelp.alerts.dispatcher import Dispatcher
from yourtradinghelp.core.config import Config
from yourtradinghelp.core.schemas import EnsembleSignal, PositionPlan, Signal
from yourtradinghelp.data.context import market_snapshot
from yourtradinghelp.data.indicator_context import build_context as build_indicator_context
from yourtradinghelp.data.news.collect import (
    DEFAULT_WINDOW,
    attach_moves,
    news_for,
    parse_window,
    sentiment_summary,
)
from yourtradinghelp.data.store import Store
from yourtradinghelp.profiles.model import Profile
from yourtradinghelp.scan import Progress, ScanResult, load_visible, run_scan
from yourtradinghelp.strategies.registry import get_strategy

log = logging.getLogger(__name__)
Emit = Callable[[str, dict[str, Any]], object]


@dataclass
class PipelineResult:
    scan: ScanResult
    briefs: dict[str, BriefResult] = field(default_factory=dict)
    alerts: list[dict[str, Any]] = field(default_factory=list)  # one row per symbol and channel
    notes: list[str] = field(default_factory=list)


def profile_daily_cap(cfg: Config, profile_id: str) -> int:
    share = cfg.llm.profile_brief_share
    n = max(len(cfg.profiles.active), 1)
    if isinstance(share, dict):
        return int(cfg.llm.max_briefs_per_day * float(share.get(profile_id, 0.0)))
    return cfg.llm.max_briefs_per_day // n


def macro_slice(
    profile: Profile,
    regime: str,
    bars: Any,
    market: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fam: dict[str, list[float]] = {}
    for k in profile.strategies:
        s = get_strategy(k)
        fam.setdefault(s.family, []).append(float(cast(Any, s.regime_affinity).get(regime, 1.0)))
    aff = {f: sum(v) / len(v) for f, v in fam.items()}
    return macro_inputs(bars, regime, aff, market)


def make_context_for(
    store: Store,
    cfg: Config,
    profile: Profile,
    es: EnsembleSignal,
    bars: Any,
    scan_id: str,
    now: datetime,
    *,
    macro: dict[str, Any] | None,
) -> tuple[AgentContext, list[dict[str, Any]]]:
    window = parse_window(
        str(cfg.news.get("window", DEFAULT_WINDOW).get(profile.asset_class, "7d"))
    )
    raw = news_for(store, es.symbol, now, window, int(cfg.news.get("max_items_per_brief", 15)))
    items = attach_moves(raw, bars)
    audit = audit_voters(store, cfg, profile, es.symbol, [v.strategy_key for v in es.votes], bars)
    ictx = build_indicator_context(
        store, cfg, profile, es.symbol, bars, decision_time=pd.Timestamp(now)
    )
    row = store.query_df("SELECT * FROM instruments WHERE symbol=?", [es.symbol])
    market, mevents = market_slice(
        profile.asset_class,
        es.symbol,
        bars,
        ictx,
        {str(k): v for k, v in row.iloc[0].to_dict().items()} if len(row) else None,
        now,
    )
    ctx = build_context(
        es, bars, events=mevents, market=market, scan_id=scan_id, asset_class=profile.asset_class, risk=cfg.risk, leaderboard=audit.pop("leaderboard", []),
        news_items=items, sentiment=sentiment_summary(store, es.symbol, now), macro=macro, audit=audit,
    )  # fmt: skip
    return ctx, items


def explain_signals(
    store: Store, cfg: Config, profile: Profile, scan: ScanResult, llm: LLMRouter, *,
    now: datetime, symbols: list[str] | None = None, emit: Emit | None = None, forced_agents: list[str] | None = None,
    progress: Progress | None = None,
) -> dict[str, BriefResult]:  # fmt: skip
    """Briefs for the signals of one scan, within the caps."""
    bars_by, _ = load_visible(store, cfg, profile, [s.symbol for s in scan.signals], now)
    alert_syms = {a["symbol"] for a in scan.alerts}
    order = sorted(
        (s for s in scan.signals if symbols is None or s.symbol in symbols),
        key=lambda s: (s.symbol not in alert_syms, -s.confidence, s.symbol),
    )
    graph = BriefGraph(llm, emit=emit)
    key = f"{profile.id}:{scan.scan_id}"
    stored = load_macro(
        store, profile.id, scan.scan_id
    )  # a rerun of the same scan reuses its Macro view
    macro: dict[str, Any] | None = stored["backdrop"]["slice"] if stored else None
    cache: dict[str, dict[str, Any]] = {key: stored["backdrop"]["output"]} if stored else {}
    res: dict[str, BriefResult] = {}
    cap_day = profile_daily_cap(cfg, profile.id)
    n_llm = 0
    say = progress or (lambda _f, _s: None)
    for n, es in enumerate(order):
        say(n / max(len(order), 1), f"brief {es.symbol}")
        limited = (
            n_llm >= cfg.llm.max_briefs_per_scan or llm.usage.briefs_today(profile.id) >= cap_day
        )
        bars = bars_by[es.symbol]
        if macro is None and not limited:
            market = market_snapshot(store, now, profile.watchlist)
            macro = macro_slice(
                profile, es.regime, bars, market
            )  # the first brief of the scan fixes the backdrop
        ctx, items = make_context_for(
            store, cfg, profile, es, bars, scan.scan_id, now, macro=None if limited else macro
        )
        plan = route(
            asset_class=profile.asset_class, confidence=es.confidence, news_count=len(items), audit=ctx.audit,
            first_in_scan=key not in cache and not limited, budget_limited=limited, enabled=cfg.llm.enabled_agents,
            forced=forced_agents,
        )  # fmt: skip
        r = graph.run(ctx, plan, macro_cache=cache)
        if key in cache and not stored and macro is not None:
            save_macro(
                store, profile.id, scan.scan_id, es.ts, {"slice": macro, "output": cache[key]}
            )
            stored = {"scan_id": scan.scan_id}
        save_brief(store, llm.usage, r)
        if not limited:
            n_llm += 1
            llm.usage.count_brief(profile.id)
        res[es.symbol] = r
    return res


def new_bar_events(
    store: Store, cfg: Config, profile: Profile, symbols: list[str], now: datetime
) -> list[dict[str, Any]]:
    """`bar.new` payloads: the latest final, completed bar of each symbol on the profile's bar
    size, so the app can draw the live candle. Only final bars are sent (spec 6.1)."""
    bars_by, _ = load_visible(store, cfg, profile, symbols, now)
    out = []
    for sym, b in sorted(bars_by.items()):
        r = b.iloc[-1]
        out.append({
            "symbol": sym, "timeframe": profile.timeframe, "profile": profile.id,
            "ts": b.index[-1].isoformat(), "close_ts": r["close_ts"].isoformat(),
            "open": float(r["open"]), "high": float(r["high"]), "low": float(r["low"]),
            "close": float(r["close"]), "volume": float(r["volume"]), "final": True,
        })  # fmt: skip
    return out


def run_pipeline(
    store: Store, cfg: Config, profile: Profile, *, llm: LLMRouter | None = None, dispatcher: Dispatcher | None = None,
    symbols: list[str] | None = None, now: datetime | None = None, priors: dict[str, float] | None = None,
    emit: Emit | None = None, progress: Progress | None = None, explain: bool = True,
) -> PipelineResult:  # fmt: skip
    now = now or datetime.now(UTC)
    scan = run_scan(store, cfg, profile, symbols=symbols, now=now, priors=priors, progress=progress)
    out = PipelineResult(scan)
    try:  # the portfolio plan of this scan (spec 6.6.2); paper orders read it, nothing else does
        from yourtradinghelp.portfolio.plan import build_plan

        plan = build_plan(store, cfg, profile, scan.scan_id)
        if plan is not None and emit:
            emit("portfolio.plan", plan.as_json())
    except Exception as e:  # noqa: BLE001 - a plan failure must not lose the scan
        log.warning("portfolio plan failed for %s: %s", scan.scan_id, e)
        out.notes.append(f"portfolio plan failed: {e}")
    if emit:
        for ev in new_bar_events(store, cfg, profile, [s.symbol for s in scan.signals], now):
            emit("bar.new", ev)
        for s in scan.signals:
            emit("signal.new", {"symbol": s.symbol, "profile": profile.id, "action": s.action, "score": s.score, "confidence": s.confidence, "regime": s.regime, "scan_id": scan.scan_id})  # fmt: skip
        for c in scan.changes:
            emit("signal.changed", {"symbol": c["symbol"], "from": c["from"], "to": c["to"], "confidence": c["confidence"], "profile": profile.id})  # fmt: skip
    if explain and llm is not None:
        out.briefs = explain_signals(
            store, cfg, profile, scan, llm, now=now, emit=emit, progress=progress
        )
    if dispatcher is not None:
        by_sym = {s.symbol: s for s in scan.signals}
        for a in scan.alerts:
            b = out.briefs.get(a["symbol"])
            sent = dispatcher.dispatch(
                by_sym[a["symbol"]], b.brief.model_dump() if b else None,
                grounded=b.grounded if b else None, budget_limited=b.budget_limited if b else False,
            )  # fmt: skip
            out.alerts += [{"symbol": a["symbol"], "reason": a["reason"], **s} for s in sent]
    return out


def load_latest_signal(
    store: Store, profile: Profile, symbol: str
) -> tuple[EnsembleSignal, str] | None:
    """The newest stored ensemble signal of a symbol with its votes (for `explain`)."""
    df = store.query_df(
        "SELECT * FROM ensemble_signals WHERE profile_id=? AND symbol=? ORDER BY ts DESC LIMIT 1",
        [profile.id, symbol],
    )
    if df.empty:
        return None
    r = df.iloc[0]
    ts = pd.Timestamp(r["ts"]).tz_localize(UTC).to_pydatetime()
    vdf = store.query_df(
        "SELECT * FROM signals WHERE scan_id=? AND symbol=? AND profile_id=? ORDER BY strategy_key",
        [r["scan_id"], symbol, profile.id],
    )
    votes = [
        Signal(
            symbol=symbol,
            ts=ts,
            timeframe=v["timeframe"],
            profile_id=profile.id,
            strategy_key=v["strategy_key"],
            family=v["family"],
            action=v["action"],
            confidence=float(v["confidence"]),
            reason=v["reason"],
            evidence=json.loads(v["evidence"]),
            horizon_days=int(v["horizon_days"] or 1),
        )  # fmt: skip
        for _, v in vdf.iterrows()
    ]
    es = EnsembleSignal(
        symbol=symbol, ts=ts, timeframe=r["timeframe"], profile_id=profile.id, action=r["action"], score=float(r["score"]),
        confidence=float(r["confidence"]), regime=r["regime"], votes=votes, weights=json.loads(r["weights"]),
        sizing=PositionPlan(**json.loads(r["sizing"])) if r["sizing"] else None,
    )  # fmt: skip
    return es, str(r["scan_id"])


def explain_latest(
    store: Store, cfg: Config, profile: Profile, symbol: str, llm: LLMRouter, *, emit: Emit | None = None,
    forced_agents: list[str] | None = None, progress: Progress | None = None,
) -> BriefResult:  # fmt: skip
    """`yth explain SYMBOL`: a brief for the newest stored signal (no new scan)."""
    got = load_latest_signal(store, profile, symbol)
    if got is None:
        raise ValueError(f"no stored signal for {symbol} in profile {profile.id}; run: yth scan")
    es, sid = got
    scan = ScanResult(sid, profile.id, es.ts, signals=[es])
    now = es.ts + timedelta(seconds=cfg.data.latency_s + 5)
    return explain_signals(
        store,
        cfg,
        profile,
        scan,
        llm,
        now=now,
        emit=emit,
        forced_agents=forced_agents,
        progress=progress,
    )[symbol]
