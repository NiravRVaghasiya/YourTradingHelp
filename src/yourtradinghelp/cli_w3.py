"""Week 3 CLI commands: explain, agents, llm, fetch-news (registered onto the main app)."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer

from yourtradinghelp.core.config import ConfigError

DEFAULT_CONFIG = Path("config/yourtradinghelp.yaml")
ConfigOpt = Annotated[Path, typer.Option("--config", help="Path to yourtradinghelp.yaml")]


def register(app: typer.Typer) -> None:
    from yourtradinghelp.cli import (  # late import: cli imports this module last
        _fail,
        _load,
        _open_store,
    )

    def profile_of(cfg: object, config: Path, pid: str | None):  # type: ignore[no-untyped-def]
        from yourtradinghelp.profiles.loader import load_profiles

        profiles = load_profiles(config.parent / "profiles.yaml")
        pid = pid or cfg.profiles.active[0]  # type: ignore[attr-defined]
        if pid not in profiles:
            raise _fail(f"unknown profile {pid!r}; known: {sorted(profiles)}")
        return profiles[pid]

    @app.command()
    def explain(
        symbol: str,
        agents: Annotated[
            str | None, typer.Option("--agents", help="Override the Orchestrator")
        ] = None,
        profile: Annotated[str | None, typer.Option("--profile")] = None,
        config: ConfigOpt = DEFAULT_CONFIG,
    ) -> None:
        """Write a brief for the latest signal of SYMBOL."""
        from yourtradinghelp.agents.factory import make_router
        from yourtradinghelp.agents.schemas import AGENT_NAMES
        from yourtradinghelp.pipeline import explain_latest

        cfg, _inst, data_dir = _load(config)
        forced = [a.strip() for a in agents.split(",") if a.strip()] if agents else None
        bad = [a for a in forced or [] if a not in AGENT_NAMES]
        if bad:
            raise _fail(f"unknown agents {bad}; known: {list(AGENT_NAMES)}")
        pr = profile_of(cfg, config, profile)
        with _open_store(data_dir) as st:
            llm = make_router(cfg, config.parent, st)
            try:
                r = explain_latest(st, cfg, pr, symbol, llm, forced_agents=forced)
            except (ValueError, ConfigError) as e:
                raise _fail(str(e), 1) from e
        b = r.brief
        typer.echo(f"{b.headline}\n")
        typer.echo(f"summary: {b.summary}\nfor: {b.bull_case}\nagainst: {b.bear_case}")
        for k in ("market_view", "news_summary", "macro_backdrop"):
            if getattr(b, k):
                typer.echo(f"{k}: {getattr(b, k)}")
        typer.echo(f"what would change my mind: {b.what_would_change_my_mind}")
        typer.echo(
            f"\nagents: {', '.join(r.agents_called)} | provider: {r.provider} | grounded: {r.grounded} "
            f"(score {b.grounding_score:.2f}) | evidence: {b.evidence_quality} | critic: {r.critic_verdict}"
            + (f" | missing: {', '.join(r.missing_agents)}" if r.missing_agents else "")
            + (" | budget limited" if r.budget_limited else "")
        )
        typer.echo("Educational signal, not advice.")

    agents_app = typer.Typer(help="Agent team")
    llm_app = typer.Typer(help="Model-agnostic LLM layer")
    app.add_typer(agents_app, name="agents")
    app.add_typer(llm_app, name="llm")

    @agents_app.command("list")
    def agents_list(config: ConfigOpt = DEFAULT_CONFIG) -> None:
        """Agents, aliases, prompt versions and routing rules."""
        from yourtradinghelp.agents.llm.routing import DEFAULT_ALIAS
        from yourtradinghelp.agents.prompts import load_prompt
        from yourtradinghelp.agents.router import BUILT_SPECIALISTS
        from yourtradinghelp.agents.schemas import AGENT_NAMES

        cfg, _i, _d = _load(config)
        for a in AGENT_NAMES:
            alias = cfg.llm.agents.get(a) or DEFAULT_ALIAS.get(a, "fast")
            built = (
                a
                in (
                    "orchestrator",
                    "analyst",
                    "risk",
                    "critic",
                    "brief",
                    "news",
                    "macro",
                    "auditor",
                )
                or a in BUILT_SPECIALISTS
            )
            ver = "rules" if a == "orchestrator" else (load_prompt(a).version if built else "-")
            typer.echo(
                f"{a:13} alias={alias:7} prompt={ver:6} {'enabled' if a in cfg.llm.enabled_agents else 'disabled':9} {'' if built else '(market specialist: Weeks 6-7)'}"
            )
        typer.echo(
            "routing: asset class -> one specialist; news in window -> News; weak voter evidence or confidence >= 0.6 -> Auditor; first symbol of a scan -> Macro"
        )

    @llm_app.command("presets")
    def llm_presets(
        search: Annotated[str, typer.Option("--search")] = "", config: ConfigOpt = DEFAULT_CONFIG
    ) -> None:
        """Browse the provider preset catalog."""
        from yourtradinghelp.agents.llm.registry import load_presets, search_presets

        presets = load_presets(config.parent / "llm_providers.yaml")
        for n in search_presets(presets, search):
            p = presets[n]
            typer.echo(
                f"{n:22} {p['group']:10} {p['protocol']:9} key={p.get('key_env') or '-':26} {'local' if p.get('local') else ''}"
            )

    def _router(config: Path):  # type: ignore[no-untyped-def]
        from yourtradinghelp.agents.factory import make_router

        cfg, _i, _d = _load(config)
        return cfg, make_router(cfg, config.parent, None)

    @llm_app.command("test")
    def llm_test(
        provider: str,
        model: Annotated[str, typer.Option("--model")],
        config: ConfigOpt = DEFAULT_CONFIG,
    ) -> None:
        """Test a provider: auth, latency and one structured-output probe."""
        _cfg, r = _router(config)
        if provider not in r.reg.providers:
            raise _fail(f"unknown provider {provider!r}; configured: {sorted(r.reg.providers)}")
        res = r.probe(provider, model)
        typer.echo(res)
        if not res["ok"]:
            raise typer.Exit(1)

    @llm_app.command("models")
    def llm_models(provider: str, config: ConfigOpt = DEFAULT_CONFIG) -> None:
        """List a provider's models (context size and prices where it reports them)."""
        from yourtradinghelp.agents.llm.types import LLMError

        _cfg, r = _router(config)
        if provider not in r.reg.providers:
            raise _fail(f"unknown provider {provider!r}")
        try:
            for m in r.reg.discover(provider):
                typer.echo(
                    f"{m.id}  ctx={m.context_window or '?'}  in=${m.price_in if m.price_in is not None else '?'}/M  out=${m.price_out if m.price_out is not None else '?'}/M"
                )
        except LLMError as e:
            raise _fail(str(e), 1) from e

    @llm_app.command("route")
    def llm_route(config: ConfigOpt = DEFAULT_CONFIG) -> None:
        """How each agent's alias resolves right now, skipped (capped, broken, blocked) providers included."""
        from yourtradinghelp.agents.schemas import AGENT_NAMES

        cfg, r = _router(config)
        for row in r.route_table(
            [a for a in AGENT_NAMES if a in cfg.llm.enabled_agents and a != "orchestrator"]
        ):
            typer.echo(f"{row['agent']:12} alias={row['alias']:7} -> {row['uses']}")
            for e in row["chain"]:
                typer.echo(
                    f"    {e['ref']}: {'skipped, ' + e['skip'] if e['skip'] else 'available'}"
                )

    @llm_app.command("usage")
    def llm_usage(
        month: Annotated[bool, typer.Option("--month")] = False, config: ConfigOpt = DEFAULT_CONFIG
    ) -> None:
        """Spend and calls by provider and model."""
        from yourtradinghelp.agents.factory import make_router

        cfg, _i, data_dir = _load(config)
        with _open_store(data_dir) as st:
            u = make_router(cfg, config.parent, st).usage
            today = datetime.now(UTC).date()
            rep = u.report(today.replace(day=1) if month else today, today)
            typer.echo(rep.to_string(index=False) if not rep.empty else "no calls in this period")
            typer.echo(
                f"month spend: ${u.spend_month_usd():.4f} (cap {cfg.llm.budget.monthly_cap} {cfg.llm.budget.currency} at {cfg.llm.budget.usd_rate} per USD)"
            )

    @llm_app.command("eval")
    def llm_eval(
        models: Annotated[
            str,
            typer.Option(
                "--models",
                help="Comma list of provider/model; `fake` runs the offline matrix, `presets` the routing presets",
            ),
        ] = "fake",
        ablation: Annotated[
            bool, typer.Option("--ablation", help="4 core agents versus all 12")
        ] = False,
        config: ConfigOpt = DEFAULT_CONFIG,
    ) -> None:
        """Run the agent eval suites across models (spec 11.5)."""
        from yourtradinghelp.evals.run import ablation as run_ablation
        from yourtradinghelp.evals.run import format_matrix, run_matrix

        cfg, _i, data_dir = _load(config)
        with _open_store(data_dir / "evals") as st:
            res = run_matrix(
                cfg, config.parent, st, [m.strip() for m in models.split(",") if m.strip()]
            )
        typer.echo(format_matrix(res))
        if ablation:
            for label, m in run_ablation(cfg, config.parent).items():
                typer.echo(
                    f"{label}: grounding {m['grounding_rate']:.3f}, judge {m['judge_faithfulness']:.2f}/{m['judge_clarity']:.2f}, event recall {m['event_risk_recall']:.2f}, tokens/brief {m['tokens_per_brief']:.0f}, cost/brief ${m['cost_per_brief_usd']:.4f}, latency {m['latency_s_per_brief']:.3f}s"
                )

    @app.command("fetch-news")
    def fetch_news(
        symbols: Annotated[str | None, typer.Option("--symbols")] = None,
        source: Annotated[
            str | None, typer.Option("--source", help="rss, gdelt, finnhub or synthetic")
        ] = None,
        config: ConfigOpt = DEFAULT_CONFIG,
    ) -> None:
        """Collect news, dedupe and score sentiment (`yth fetch news` in the spec)."""
        from yourtradinghelp.data.news.base import UrllibFetcher
        from yourtradinghelp.data.news.collect import collect_news

        cfg, _i, data_dir = _load(config)
        syms = [s.strip() for s in symbols.split(",") if s.strip()] if symbols else cfg.watchlist
        sources = [source] if source else list(cfg.news.get("sources", ["rss", "gdelt"]))
        ua = os.environ.get("SEC_USER_AGENT") or "YourTradingHelp research tool"
        with _open_store(data_dir) as st:
            counts = collect_news(
                st, syms, datetime.now(UTC), sources=sources, fetcher=UrllibFetcher(ua)
            )
        for s, n in counts.items():
            typer.echo(f"{s}: {n} items")


def run_scan_cli(st: Any, cfg: Any, config: Path, profile: Any, syms: Any, explain: bool) -> Any:
    """`yth scan [--explain]`: scan, briefs for the signals and alerts to the enabled channels."""
    from yourtradinghelp.agents.factory import make_router
    from yourtradinghelp.agents.llm.types import UrllibTransport
    from yourtradinghelp.alerts.dispatcher import Dispatcher, build_channels
    from yourtradinghelp.cli import _priors
    from yourtradinghelp.pipeline import run_pipeline

    chans, notes = build_channels(cfg.alerts, os.environ, UrllibTransport())
    for n in notes:
        typer.echo(f"warning: {n}", err=True)
    out = run_pipeline(
        st, cfg, profile, llm=make_router(cfg, config.parent, st) if explain else None,
        dispatcher=Dispatcher(st, chans), symbols=syms, priors=_priors(config), explain=explain,
    )  # fmt: skip
    for sym, r in sorted(out.briefs.items()):
        typer.echo(
            f"brief {sym}: {r.brief.headline} [{'grounded' if r.grounded else 'template section'}{', budget limited' if r.budget_limited else ''}; {len(r.agents_called)} agents; {r.provider}]"
        )
    for a in out.alerts:
        typer.echo(f"alert {a['symbol']} ({a['reason']}) -> {a['channel']}: {a['status']}")
    return out
