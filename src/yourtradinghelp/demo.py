"""`yth demo`: synthetic data -> scan -> briefs -> alert -> backtest, fully offline (spec 8.1, G5).

Uses only the `synthetic` adapter and the built-in `demo` LLM provider, so it works with networking
disabled and without any key. It writes to its own data directory so it never touches real bars.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from yourtradinghelp.agents.factory import make_router
from yourtradinghelp.alerts.dispatcher import CaptureChannel, Dispatcher, format_alert
from yourtradinghelp.backtest.runner import run_symbol
from yourtradinghelp.core.config import Config, Instrument, LlmCfg
from yourtradinghelp.data.fetch import fetch_symbol
from yourtradinghelp.data.news.collect import collect_news
from yourtradinghelp.data.store import Store
from yourtradinghelp.data.synthetic import SyntheticAdapter, default_calendar
from yourtradinghelp.pipeline import run_pipeline
from yourtradinghelp.profiles.loader import load_profiles
from yourtradinghelp.strategies.registry import get_strategy


def run_demo(
    cfg: Config,
    instruments: dict[str, Instrument],
    config_dir: Path,
    data_dir: Path,
    *,
    echo: Callable[[str], object] = print,
    now: datetime | None = None,
) -> dict[str, object]:
    from yourtradinghelp.cli import format_board  # local import: cli imports this module lazily

    now = now or datetime.now(UTC)
    profiles = load_profiles(config_dir / "profiles.yaml")
    profile = profiles[cfg.profiles.active[0]]
    symbols = profile.watchlist[:4]

    def cal(sym: str) -> str:
        return instruments[sym].calendar if sym in instruments else default_calendar(sym)

    with Store.open(data_dir) as st:
        st.upsert_instruments(instruments.values())
        echo(
            f"demo: generating {len(symbols)} synthetic series ({cfg.data.history_years} years each), no network"
        )
        adapter = SyntheticAdapter(calendar_of=cal)
        for s in symbols:
            fetch_symbol(st, adapter, s, cfg=cfg.data, calendar=cal(s), now=now)
        # offline LLM layer: only the built-in demo provider, no network and no key
        llm_cfg = LlmCfg.model_validate({"providers": [], "aliases": {}, "max_briefs_per_scan": 3})
        demo_cfg = cfg.model_copy(
            update={
                "data": cfg.data.model_copy(update={"primary": "synthetic", "fallback": None}),
                "llm": llm_cfg,
            }
        )
        collect_news(st, symbols, now, sources=["synthetic"])
        chan = CaptureChannel("demo")
        llm = make_router(demo_cfg, config_dir, st, env={})
        # a silent baseline scan a month earlier, so today's scan can have changes to alert on
        run_pipeline(
            st, demo_cfg, profile, symbols=symbols, now=now - timedelta(days=31), explain=False
        )
        for k in (
            profile.strategies
        ):  # out-of-sample records for the Auditor (retraining strategies skipped for speed)
            strat = get_strategy(k)
            if not strat.is_trainable():
                run_symbol(st, demo_cfg, profile, strat, symbols[0])
        out = run_pipeline(
            st,
            demo_cfg,
            profile,
            llm=llm,
            dispatcher=Dispatcher(st, [chan]),
            symbols=symbols,
            now=now,
        )
        res = out.scan
        echo(format_board(res))
        for sym, r in sorted(out.briefs.items()):
            echo(
                f"\nbrief {sym}: {r.brief.headline}  [{len(r.agents_called)} agents, "
                f"{'grounded' if r.grounded else 'template section'}"
                f"{', budget limited' if r.budget_limited else ''}, provider {r.provider}]"
            )
            if not r.budget_limited:  # the full brief of every LLM-written one
                echo(
                    f"  {r.brief.summary}\n  against: {r.brief.bear_case}\n"
                    f"  what would change my mind: {r.brief.what_would_change_my_mind}"
                )
        if chan.messages:
            echo(
                f"\nalerts ({len(chan.messages)}), demo channel:\n" + "\n---\n".join(chan.messages)
            )
        else:
            top = max(res.signals, key=lambda s: s.confidence)
            tb = out.briefs.get(top.symbol)
            echo(
                "\nno alert today: the rule fires only when an action changes or confidence crosses 0.6 "
                "upward. Preview of the top signal's alert:\n"
                + format_alert(
                    top, tb.brief.model_dump() if tb else None, grounded=tb.grounded if tb else None
                )
            )
        key = profile.strategies[0]
        runs = run_symbol(st, demo_cfg, profile, get_strategy(key), symbols[0])
        full = runs["full"].result
        bh = full.benchmark_metrics
        echo(
            f"\nbacktest {symbols[0]} {key} ({', '.join(runs)} slices): CAGR {full.metrics['cagr'] * 100:.2f}% vs buy-and-hold "
            f"{bh['cagr'] * 100:.2f}%, Sharpe {full.metrics['sharpe']:.2f} vs {bh['sharpe']:.2f}, {full.n_trades} trades"
        )
        echo(
            "synthetic data: results say nothing about real markets. Educational research tool, paper only."
        )
        return {"scan": res, "runs": runs, "briefs": out.briefs, "alerts": chan.messages}
