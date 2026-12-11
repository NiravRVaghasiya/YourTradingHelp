"""The `IndicatorContext` every run shares (backtest, walk-forward, scan, API): calendar and
sessions, the benchmark, stored context series and events, and the universe's bars.

Before Week 7 the runner passed only the calendar, so indicators that read context (`shiller_cape`)
or other symbols got nothing. Visibility is the indicators' job (`available_from <= close_ts`,
`features/_ctx.py`); this module only loads what the store holds.

Config keys (all under `context:` in `yourtradinghelp.yaml`, all optional):
  universe:   [symbols]        extra symbols for breadth, currency strength and ratios
  benchmarks: {SYMBOL: ETF}    relative-strength benchmark per symbol (default SPY for stocks/ETFs)
"""

from __future__ import annotations

import json

import pandas as pd

from yourtradinghelp.core.config import Config, Instrument
from yourtradinghelp.data.store import Store
from yourtradinghelp.features.base import IndicatorContext
from yourtradinghelp.profiles.model import Profile

DEFAULT_BENCHMARK = {"equity": "SPY", "etf_index": "SPY"}
EVENT_PREFIX = "EVENT:"


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ("ts", "available_from", "published_at"):
        if c in out:
            out[c] = pd.to_datetime(out[c], utc=True)
    return out


def load_series(store: Store, symbol: str) -> dict[str, pd.DataFrame]:
    """Global series by id and this symbol's `KIND:SYMBOL` series under `KIND`, plus its
    corporate events under `EVENT:<type>` (value = payload `value`, 1.0 when absent)."""
    out: dict[str, pd.DataFrame] = {}
    df = store.query_df(
        "SELECT series_id, ts, value, published_at, available_from FROM context_series"
        " WHERE value IS NOT NULL AND available_from IS NOT NULL"
    )
    for sid, g in df.groupby("series_id"):
        key = str(sid)
        head, _, tail = key.partition(":")
        if tail == symbol and head not in ("RATE",):
            key = head
        elif tail and head not in ("RATE",):
            continue  # another symbol's series
        out[key] = _norm(g.drop(columns="series_id"))
    ev = store.query_df(
        "SELECT event_type, event_ts, available_from, payload FROM corporate_events"
        " WHERE symbol=? AND available_from IS NOT NULL",
        [symbol],
    )
    for et, g in ev.groupby("event_type"):
        vals = []
        for p in g["payload"]:
            try:
                vals.append(float(json.loads(p).get("value", 1.0)) if p else 1.0)
            except (ValueError, TypeError, AttributeError):
                vals.append(1.0)
        out[f"{EVENT_PREFIX}{et}"] = _norm(
            pd.DataFrame(
                {"ts": g["event_ts"], "value": vals, "available_from": g["available_from"]}
            )
        )
    return out


def universe_symbols(cfg: Config, profile: Profile, symbol: str) -> list[str]:
    extra = cfg.context.get("universe", []) if isinstance(cfg.context, dict) else []
    seen: dict[str, None] = {}
    for s in [*profile.watchlist, *cfg.watchlist, *extra]:
        seen.setdefault(str(s))
    return [s for s in seen if s != symbol]


def benchmark_symbol(cfg: Config, symbol: str, asset_class: str) -> str | None:
    m = cfg.context.get("benchmarks", {}) if isinstance(cfg.context, dict) else {}
    return m.get(symbol) or DEFAULT_BENCHMARK.get(asset_class)


def build_context(
    store: Store,
    cfg: Config,
    profile: Profile,
    symbol: str,
    bars: pd.DataFrame,
    *,
    instrument: Instrument | None = None,
    decision_time: pd.Timestamp | None = None,
) -> IndicatorContext:
    """Context for one symbol. Other symbols' bars are read on the profile's timeframe, final
    only, and cut at `decision_time` when given (a scan), else at the frame's last close."""
    tf = profile.timeframe
    sources = [s for s in (cfg.data.primary, cfg.data.fallback) if s]
    cut = decision_time
    if cut is None and "close_ts" in bars.columns and len(bars):
        cut = pd.Timestamp(bars["close_ts"].iloc[-1])

    def read(sym: str) -> pd.DataFrame:
        b = store.read_bars(
            sym, tf, sources=sources, final_only=True, adjusted=cfg.data.use_adjusted
        )
        if cut is not None and not b.empty:
            b = b[b["close_ts"] <= cut]
        return b

    universe: dict[str, pd.DataFrame] = {}
    for sym in universe_symbols(cfg, profile, symbol):
        b = read(sym)
        if not b.empty:
            universe[sym] = b
    bench = None
    bs = benchmark_symbol(cfg, symbol, profile.asset_class)
    if bs and bs != symbol:
        got = universe.get(bs)
        b2 = got if got is not None else read(bs)
        bench = None if b2.empty else b2
    return IndicatorContext(
        benchmark=bench,
        context=load_series(store, symbol),
        calendar=profile.calendar,
        sessions=cfg.sessions,
        spread=instrument.spread if instrument else None,
        timeframe=tf,
        symbol=symbol,
        pip_size=instrument.pip_size if instrument else None,
        universe=universe,
    )
