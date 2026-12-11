"""Week 8 CLI commands: `pairs screen`, `regime compare`, `portfolio backtest` (spec 8.1)."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Annotated, Any

import typer

DEFAULT_CONFIG = Path("config/yourtradinghelp.yaml")
ConfigOpt = Annotated[Path, typer.Option("--config", help="Path to yourtradinghelp.yaml")]


def pair_candidates(cfg: Any, profile: Any) -> list[tuple[str, str]]:
    """`pairs.candidates` when listed, else every pair of the profile's watchlist (no sector data
    is stored, so "same sector" cannot be checked; each candidate counts as a trial)."""
    listed = [tuple(p) for p in (cfg.pairs.get("candidates") or []) if len(p) == 2]
    if listed:
        return [(str(a), str(b)) for a, b in listed]
    wl = profile.watchlist or cfg.watchlist
    return list(combinations(wl, 2))


def screen_pairs(store: Any, cfg: Any, profile: Any) -> list[dict[str, Any]]:
    import numpy as np
    import pandas as pd

    from yourtradinghelp.core.ids import stable_hash
    from yourtradinghelp.strategies.statarb.pairs_coint import SCREEN_BARS, screen

    rows = []
    hl = tuple(cfg.pairs.get("half_life", [3, 60]))
    p_max = float(cfg.pairs.get("coint_p", 0.05))
    for a, b in pair_candidates(cfg, profile):
        ba = store.read_bars(a, profile.timeframe, final_only=True)
        bb = store.read_bars(b, profile.timeframe, final_only=True)
        idx = ba.index.intersection(bb.index)
        pid = stable_hash("pair", profile.id, a, b)
        if len(idx) < SCREEN_BARS:
            rows.append({"pair_id": pid, "a": a, "b": b, "status": "no data", "passed": False})
            continue
        la = np.log(ba.loc[idx, "close"].to_numpy(float))[-SCREEN_BARS:]
        lb = np.log(bb.loc[idx, "close"].to_numpy(float))[-SCREEN_BARS:]
        sc = screen(la, lb, p_max=p_max, hl=(float(hl[0]), float(hl[1])))
        status = "active" if sc.passed else "suspended"
        rows.append({"pair_id": pid, "a": a, "b": b, "status": status, **sc.as_dict()})
        store.execute("DELETE FROM pairs WHERE pair_id=?", [pid])
        store.execute(
            "INSERT INTO pairs VALUES (?,?,?,?,?,?,?,?,?)",
            [pid, a, b, profile.id, pd.Timestamp(idx[-1]).tz_convert(None).to_pydatetime(),
             sc.coint_p, sc.half_life if np.isfinite(sc.half_life) else None, sc.beta, status],
        )  # fmt: skip
    return rows


def register(app: typer.Typer) -> None:
    from yourtradinghelp.cli import _fail, _load, _open_store

    regime_app = typer.Typer(help="Regime detectors (rules, HMM)")
    app.add_typer(regime_app, name="regime")

    @regime_app.command("compare")
    def regime_compare_cmd(
        profile: Annotated[str | None, typer.Option("--profile")] = None,
        config: ConfigOpt = DEFAULT_CONFIG,
    ) -> None:
        """Backtest the ensemble under the rules and the HMM; report which one is the default."""
        from yourtradinghelp.ensemble.compare import regime_compare
        from yourtradinghelp.profiles.loader import load_profiles

        cfg, _inst, data_dir = _load(config)
        profiles = load_profiles(config.parent / "profiles.yaml")
        pid = profile or cfg.profiles.active[0]
        if pid not in profiles:
            raise _fail(f"unknown profile {pid!r}; known: {sorted(profiles)}")
        with _open_store(data_dir) as st:
            res = regime_compare(st, cfg, profiles[pid])
        typer.echo(f"regime compare  profile={pid}  (validation slice only, D12)")
        typer.echo(
            f"{'symbol':9}{'bars':>6}{'rules SR':>10}{'rules DD':>10}{'HMM SR':>9}{'HMM DD':>9}"
        )
        for r in res.rows:
            typer.echo(
                f"{r['symbol']:9}{r['bars']:6d}{r['rules']['sharpe']:10.2f}{r['rules']['max_drawdown']:10.1%}"
                f"{r['hmm']['sharpe']:9.2f}{r['hmm']['max_drawdown']:9.1%}"
            )
        typer.echo(f"winner: {res.winner}  ({res.reason})")

    port_app = typer.Typer(help="Portfolio layer (spec 6.6.2)")
    app.add_typer(port_app, name="portfolio")

    @port_app.command("backtest")
    def portfolio_backtest_cmd(
        profile: Annotated[str | None, typer.Option("--profile")] = None,
        config: ConfigOpt = DEFAULT_CONFIG,
    ) -> None:
        """Walk-forward portfolio backtest across the profile's watchlist, every cap checked."""
        from yourtradinghelp.portfolio.portfolio_bt import portfolio_backtest
        from yourtradinghelp.profiles.loader import load_profiles

        cfg, inst, data_dir = _load(config)
        profiles = load_profiles(config.parent / "profiles.yaml")
        pid = profile or cfg.profiles.active[0]
        if pid not in profiles:
            raise _fail(f"unknown profile {pid!r}; known: {sorted(profiles)}")
        with _open_store(data_dir) as st:
            try:
                res = portfolio_backtest(st, cfg, profiles[pid], inst)
            except ValueError as e:
                raise _fail(str(e), 1) from e
        pc = cfg.portfolio
        typer.echo(
            f"portfolio backtest  profile={pid}  symbols={','.join(res.symbols)}  "
            f"allocation={profiles[pid].allocation or pc.allocation}  split={res.split_date}"
        )
        keys = (
            "cagr",
            "sharpe",
            "max_drawdown",
            "ann_vol",
            "turnover",
            "benchmark_cagr",
            "benchmark_sharpe",
        )
        typer.echo(f"{'slice':12}" + "".join(f"{k:>17}" for k in keys))
        for name, m in res.slices.items():
            typer.echo(f"{name:12}" + "".join(f"{m[k]:17.3f}" for k in keys))
        f = res.slices.get("full", {})
        typer.echo(
            f"avg gross {f.get('avg_gross', 0):.2f}  avg net {f.get('avg_net', 0):.2f}  "
            f"effective bets {f.get('effective_bets', 0):.2f}  largest cluster {f.get('max_cluster_weight', 0):.2f}"
        )
        ok = "yes" if res.violations == 0 else "NO"
        typer.echo(
            f"caps respected: {ok} ({res.violations} of {res.checks['plans']} plans break a cap; "
            f"gross<={pc.max_gross}, net<={pc.max_net}, position<={cfg.risk.max_position_pct}, "
            f"cluster<={pc.model_dump().get('max_cluster_weight')})"
        )
        if res.violations:
            raise typer.Exit(1)

    @port_app.command("plan")
    def portfolio_plan_cmd(
        profile: Annotated[str | None, typer.Option("--profile")] = None,
        config: ConfigOpt = DEFAULT_CONFIG,
    ) -> None:
        """Show the portfolio plan of the profile's latest finished scan (built when missing)."""
        from yourtradinghelp.portfolio.plan import build_plan, load_plan
        from yourtradinghelp.profiles.loader import load_profiles

        cfg, _inst, data_dir = _load(config)
        profiles = load_profiles(config.parent / "profiles.yaml")
        pid = profile or cfg.profiles.active[0]
        if pid not in profiles:
            raise _fail(f"unknown profile {pid!r}; known: {sorted(profiles)}")
        with _open_store(data_dir) as st:
            r = st.query_one(
                "SELECT scan_id FROM scans WHERE profile_id=? AND status='done' "
                "ORDER BY bar_close_ts DESC LIMIT 1",
                [pid],
            )
            if r is None:
                raise _fail(f"no finished scan for {pid}; run: yth scan --profile {pid}", 1)
            sid = str(r[0])
            plan = load_plan(st, pid, sid) or build_plan(st, cfg, profiles[pid], sid)
        if plan is None:
            raise _fail("the scan has no ensemble signals", 1)
        typer.echo(f"portfolio plan  profile={pid}  scan={sid}  at {plan.ts:%Y-%m-%d %H:%M} UTC")
        for s, w in sorted(plan.weights.items(), key=lambda kv: -abs(kv[1])):
            typer.echo(f"  {s:10}{w:+8.3f}")
        if not plan.weights:
            typer.echo("  (no position: every symbol is HOLD or not sized)")
        typer.echo(
            f"gross {plan.gross:.2f}  net {plan.net:+.2f}  est vol {plan.est_vol:.1%} "
            f"(target {plan.target_vol:.1%})  clusters {len(plan.clusters)}"
        )
        for c in plan.clusters:
            if len(c) > 1:
                typer.echo(f"  cluster: {', '.join(c)}")
        typer.echo(
            "caps respected: "
            + ("yes" if not plan.violations else "NO " + ", ".join(plan.violations))
        )

    pairs_app = typer.Typer(help="Pairs trading (strategy 34)")
    app.add_typer(pairs_app, name="pairs")

    @pairs_app.command("screen")
    def pairs_screen(
        profile: Annotated[str | None, typer.Option("--profile")] = None,
        config: ConfigOpt = DEFAULT_CONFIG,
    ) -> None:
        """Run the cointegration screen on the latest 252 bars and list passing pairs."""
        from yourtradinghelp.profiles.loader import load_profiles

        cfg, _inst, data_dir = _load(config)
        profiles = load_profiles(config.parent / "profiles.yaml")
        pid = profile or cfg.profiles.active[0]
        if pid not in profiles:
            raise _fail(f"unknown profile {pid!r}; known: {sorted(profiles)}")
        pr = profiles[pid]
        if not pr.allow_short:
            typer.echo(f"note: profile {pid} does not allow shorts; pairs (34) cannot trade there")
        with _open_store(data_dir) as st:
            rows = screen_pairs(st, cfg, pr)
        typer.echo(
            f"{'pair':16}{'status':11}{'coint p':>9}{'ADF p':>8}{'half-life':>11}{'corr':>7}{'beta':>7}"
        )
        for r in rows:
            if "coint_p" not in r:
                typer.echo(f"{r['a'] + '/' + r['b']:16}{r['status']:11}")
                continue
            typer.echo(
                f"{r['a'] + '/' + r['b']:16}{r['status']:11}{r['coint_p']:9.3f}{r['adf_p']:8.3f}"
                f"{r['half_life']:11.1f}{r['corr']:7.2f}{r['beta']:7.2f}"
            )
        n = sum(bool(r.get("passed")) for r in rows)
        typer.echo(f"{n} of {len(rows)} candidates pass (each candidate counts as a trial)")
