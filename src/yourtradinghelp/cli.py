"""`yourtradinghelp` command line (spec 8.1). Week 1: init, fetch, backtest, strategies, indicators.

Every command that touches data opens the store, which takes the engine lock. When a running
engine holds it, `fetch`, `scan` and `backtest` send the work to that engine through its API
(spec 8.1) and wait for it; the other data commands fail and name the holder's pid. No command
ever opens the database while the lock is held.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer

from yourtradinghelp.core.config import (
    Config,
    ConfigError,
    Instrument,
    load_config,
    load_instruments,
    resolve_data_dir,
)
from yourtradinghelp.data.base import AdapterError, DataAdapter
from yourtradinghelp.data.fetch import fetch_with_fallback
from yourtradinghelp.data.lock import EngineBusy
from yourtradinghelp.data.store import Store
from yourtradinghelp.data.synthetic import SyntheticAdapter, default_calendar

app = typer.Typer(
    no_args_is_help=True, add_completion=False, help="YourTradingHelp signal operating system."
)
ConfigOpt = Annotated[Path, typer.Option("--config", help="Path to yourtradinghelp.yaml")]
DEFAULT_CONFIG = Path("config/yourtradinghelp.yaml")


def _fail(msg: str, code: int = 2) -> typer.Exit:
    typer.echo(f"error: {msg}", err=True)
    return typer.Exit(code)


def _load(config: Path) -> tuple[Config, dict[str, Instrument], Path]:
    try:
        cfg = load_config(config)
        inst = load_instruments(config.parent / "instruments.yaml")
    except ConfigError as e:
        raise _fail(str(e)) from e
    return cfg, inst, resolve_data_dir(config)


def _open_store(data_dir: Path) -> Store:
    try:
        return Store.open(data_dir)
    except EngineBusy as e:
        raise _fail(str(e), 3) from e


def _delegate(
    data_dir: Path, path: str, body: dict[str, Any], wait_job: bool = True
) -> dict[str, Any] | None:
    """Send work to the engine that holds the lock and wait for it. None: no engine runs."""
    import time

    from yourtradinghelp.cli_w9 import call_engine
    from yourtradinghelp.data.lock import is_locked, read_holder

    if not is_locked(data_dir):
        return None
    try:
        typer.echo("sent to the running engine", err=True)
        if not wait_job:  # answered when done; a long watchlist download can take minutes
            out: dict[str, Any] = call_engine(data_dir, "POST", path, body, timeout=1800)
            return out
        ref = call_engine(data_dir, "POST", path, body)
        while True:
            job: dict[str, Any] = call_engine(data_dir, "GET", f"/jobs/{ref['job_id']}")
            if job["status"] in ("done", "failed", "cancelled"):
                break
            time.sleep(0.5)
    except OSError as e:
        pid = (read_holder(data_dir) or {}).get("pid", "unknown")
        raise _fail(f"the engine (pid {pid}) holds the lock but does not answer: {e}", 3) from e
    except typer.BadParameter as e:  # the engine refused the request
        raise _fail(str(e), 1) from e
    if job["status"] != "done":
        raise _fail(f"engine job {job['status']}: {job.get('error')}", 1)
    return job


def fetch_symbols(
    st: Store,
    cfg: Config,
    inst: dict[str, Instrument],
    syms: list[str],
    source: str | None,
    timeframe: str,
    drop_invalid: bool,
    echo: Callable[[str], None],
) -> int:
    """Incremental download into the store; returns the number of failed symbols. Shared by
    `yth fetch` and the engine's `POST /fetch`."""

    def cal_of(sym: str) -> str:
        return inst[sym].calendar if sym in inst else default_calendar(sym)

    names = [source] if source else [n for n in (cfg.data.primary, cfg.data.fallback) if n]
    failed = 0
    st.upsert_instruments(inst.values())
    for sym in syms:
        adapters = [make_adapter(n, cal_of) for n in names]
        try:
            r = fetch_with_fallback(
                st,
                adapters,
                sym,
                cfg=cfg.data,
                calendar=cal_of(sym),
                timeframe=timeframe,
                now=datetime.now(UTC),
                on_invalid="drop" if drop_invalid else "raise",
            )
        except (AdapterError, ValueError) as e:
            echo(f"{sym}: FAILED {e}")
            failed += 1
            continue
        extra = " (full refetch: adjustment changed)" if r.full_refetch else ""
        echo(f"{sym}: {r.rows} rows from {r.source}{extra}")
        for w in r.warnings:
            echo(f"  warning: {w}")
    return failed  # fmt: skip


def fetch_before_scan(
    st: Store,
    cfg: Config,
    inst: dict[str, Instrument],
    syms: list[str],
    timeframe: str,
    echo: Callable[[str], None],
) -> None:
    """Incremental download before every scan, engine or CLI (D166). A symbol that fails is
    reported and the scan runs on what is stored; offline, nothing changes."""
    if cfg.data.auto_fetch:
        fetch_symbols(st, cfg, inst, syms, None, timeframe, False, echo)


def make_adapter(name: str, calendar_of: object = default_calendar) -> DataAdapter:
    if name == "synthetic":
        return SyntheticAdapter(calendar_of=calendar_of)  # type: ignore[arg-type]
    if name == "yahoo":
        from yourtradinghelp.data.yahoo import YahooAdapter

        return YahooAdapter()
    if name == "stooq":
        from yourtradinghelp.data.stooq import StooqAdapter

        return StooqAdapter()
    if name == "ccxt":
        from yourtradinghelp.data.ccxt_adapter import CcxtAdapter

        return CcxtAdapter()
    if name == "dukascopy":
        from yourtradinghelp.data.dukascopy import DukascopyAdapter

        return DukascopyAdapter()
    if name == "alpaca":
        from yourtradinghelp.data.alpaca import AlpacaAdapter

        return AlpacaAdapter()
    raise _fail(f"data source {name!r} is not available")


@app.callback()
def _main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(message)s"
    )
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


@app.command()
def init(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Create data/, models/, logs/ and the DuckDB file; load instruments."""
    cfg, inst, data_dir = _load(config)
    root = data_dir.parent
    for d in (data_dir, root / "models", root / "logs"):
        d.mkdir(parents=True, exist_ok=True)
    with _open_store(data_dir) as st:
        st.upsert_instruments(inst.values())
    typer.echo(f"initialised {data_dir} ({len(inst)} instruments)")
    if not (root / ".env").exists():
        typer.echo("copy .env.example to .env to add optional keys (none are needed for the demo)")


@app.command()
def fetch(
    symbols: Annotated[
        str | None, typer.Option("--symbols", help="Comma separated; default watchlist")
    ] = None,
    source: Annotated[
        str | None, typer.Option("--source", help="yahoo | stooq | synthetic")
    ] = None,
    timeframe: Annotated[str, typer.Option("--timeframe")] = "1d",
    drop_invalid: Annotated[
        bool, typer.Option("--drop-invalid", help="Drop invalid bars instead of failing")
    ] = False,
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """Incremental bar download (from max(ts) - 5 days)."""
    cfg, inst, data_dir = _load(config)
    syms = [s.strip() for s in symbols.split(",") if s.strip()] if symbols else cfg.watchlist
    report = _delegate(
        data_dir, "/fetch",
        {"symbols": syms, "source": source, "timeframe": timeframe, "drop_invalid": drop_invalid},
        wait_job=False,
    )  # fmt: skip
    if report is not None:
        typer.echo("\n".join(report["lines"]))
        failed = report["failed"]
    else:
        with _open_store(data_dir) as st:
            failed = fetch_symbols(st, cfg, inst, syms, source, timeframe, drop_invalid, typer.echo)
    if failed:
        raise typer.Exit(1)


_ROWS = [
    ("total_return", "Total return", "pct"), ("cagr", "CAGR", "pct"), ("ann_vol", "Ann. volatility", "pct"),
    ("sharpe", "Sharpe", "num"), ("sortino", "Sortino", "num"), ("max_drawdown", "Max drawdown", "pct"),
    ("calmar", "Calmar", "num"), ("win_rate", "Win rate", "pct"), ("profit_factor", "Profit factor", "num"),
    ("exposure", "Exposure", "pct"), ("turnover", "Turnover (x/yr)", "num"), ("n_trades", "Trades", "int"),
]  # fmt: skip


def _fmt(v: float, kind: str) -> str:
    if kind == "pct":
        return f"{v * 100:8.2f}%"
    if kind == "int":
        return f"{int(v):9d}"
    return f"{v:9.2f}"


def format_comparison(key: str, symbol: str, m: dict[str, float], b: dict[str, float]) -> str:
    lines = [
        f"{symbol}  {key}   (strategy vs buy-and-hold)",
        f"{'':18}{'strategy':>10}{'buy&hold':>11}",
    ]
    for k, label, kind in _ROWS:
        bv = _fmt(b[k], kind) if k != "n_trades" else "        -"
        lines.append(f"{label:18}{_fmt(m[k], kind):>10}{bv:>11}")
    lines.append(f"{'Excess CAGR':18}{_fmt(m['excess_cagr'], 'pct'):>10}")
    lines.append(f"{'Excess Sharpe':18}{_fmt(m['excess_sharpe'], 'num'):>10}")
    return "\n".join(lines)


@app.command()
def backtest(
    symbol: Annotated[str, typer.Argument(help="Symbol, e.g. SPY")],
    strategies: Annotated[
        str, typer.Option("--strategies", "--strategy", help="Keys, comma separated")
    ] = "sma_cross@20_50",
    profile: Annotated[str | None, typer.Option("--profile")] = None,
    start: Annotated[str | None, typer.Option("--start", help="YYYY-MM-DD")] = None,
    end: Annotated[str | None, typer.Option("--end", help="YYYY-MM-DD")] = None,
    grid: Annotated[
        str | None,
        typer.Option(
            "--grid", help="2-parameter sweep on the validation slice: fast=10:40:5,slow=30:120:10"
        ),
    ] = None,
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """Backtest strategies on stored bars and print metrics against buy-and-hold."""
    if grid is not None:
        _grid(symbol, strategies, profile, grid, config)
        return
    from datetime import date as _date

    from yourtradinghelp.backtest.runner import NoDataError, run_symbol
    from yourtradinghelp.profiles.loader import load_profiles
    from yourtradinghelp.strategies.base import StrategyError
    from yourtradinghelp.strategies.registry import get_strategy

    cfg, _inst, data_dir = _load(config)
    try:
        profiles = load_profiles(config.parent / "profiles.yaml")
        pid = profile or cfg.profiles.active[0]
        if pid not in profiles:
            raise _fail(f"unknown profile {pid!r}; known: {sorted(profiles)}")
        d0 = _date.fromisoformat(start) if start else None
        d1 = _date.fromisoformat(end) if end else None
        strats = [get_strategy(k.strip()) for k in strategies.split(",") if k.strip()]
    except (ConfigError, StrategyError, ValueError) as e:
        raise _fail(str(e)) from e
    body = {"symbol": symbol, "strategy_keys": [s.key for s in strats], "profile": pid,
            "start": start, "end": end}  # fmt: skip
    job = _delegate(data_dir, "/backtest", body)
    if job is not None:
        from yourtradinghelp.cli_w9 import call_engine

        for run_id in filter(None, str(job["result_ref"] or "").split(",")):
            r = call_engine(data_dir, "GET", f"/backtest/{run_id}")
            typer.echo(format_comparison(r["strategy_key"], symbol, r["metrics"], r["benchmark"]))
            typer.echo(
                f"run {run_id}  {r['start']}..{r['end']}  slice={r['slice']}  profile={pid}\n"
            )
        return
    with _open_store(data_dir) as st:
        for s in strats:
            try:
                runs = run_symbol(
                    st, cfg, profiles[pid], s, symbol, start=d0, end=d1,
                    instrument=_inst.get(symbol),
                )  # fmt: skip
            except (NoDataError, NotImplementedError) as e:
                raise _fail(str(e), 1) from e
            seen: set[str] = set()
            for label in ("full", "validation", "oos"):
                r = runs.get(label)
                if r is None:
                    continue
                typer.echo(
                    format_comparison(s.key, symbol, r.result.metrics, r.result.benchmark_metrics)
                )
                tag = f"{label}{' (OOS consumed)' if r.oos_consumed else ''}"
                split = f"  split={r.split_date}" if r.split_date else ""
                typer.echo(
                    f"run {r.result.run_id}  {r.result.start}..{r.result.end}  "
                    f"slice={tag}{split}  profile={pid}"
                )
                if label in ("full", "oos"):
                    from yourtradinghelp.backtest.costs import get_cost_model
                    from yourtradinghelp.profiles.model import for_instrument

                    pr = for_instrument(profiles[pid], _inst.get(symbol))
                    cm = get_cost_model(pr.cost_model, cfg.costs, _inst.get(symbol), symbol=symbol)
                    flat = "  eod_flat" if pr.eod_flat else ""
                    typer.echo(
                        f"costs: {cm.describe()}  session={pr.session} bars={pr.timeframe}{flat}"
                    )
                for w in r.warnings:
                    if w not in seen:
                        typer.echo(f"warning: {w}")
                        seen.add(w)
                typer.echo("")


def _grid(symbol: str, key: str, profile: str | None, grid: str, config: Path) -> None:
    import numpy as np

    from yourtradinghelp.backtest.robustness import grid_backtest, parse_grid
    from yourtradinghelp.backtest.runner import NoDataError
    from yourtradinghelp.profiles.loader import load_profiles
    from yourtradinghelp.strategies.base import StrategyError

    cfg, inst, data_dir = _load(config)
    try:
        profiles = load_profiles(config.parent / "profiles.yaml")
        pid = profile or cfg.profiles.active[0]
        if pid not in profiles:
            raise _fail(f"unknown profile {pid!r}; known: {sorted(profiles)}")
        g = parse_grid(grid)
    except (ConfigError, ValueError) as e:
        raise _fail(str(e)) from e
    with _open_store(data_dir) as st:
        try:
            res = grid_backtest(
                st, cfg, profiles[pid], key.split(",")[0].strip(), symbol, g,
                instrument=inst.get(symbol),
            )  # fmt: skip
        except (NoDataError, StrategyError, ValueError) as e:
            raise _fail(str(e), 1) from e
    n1, n2 = res.names
    typer.echo(f"{key} on {symbol}: validation-slice Sharpe, {n1} (rows) x {n2} (columns)")
    typer.echo(f"{'':>8}" + "".join(f"{v:>8}" for v in res.axes[1]))
    for i, v in enumerate(res.axes[0]):
        cells = "".join(
            f"{'-':>8}" if np.isnan(x) else f"{x:8.2f}{'*' if (i, j) == res.chosen else ''}"
            for j, x in enumerate(res.sharpe[i])
        )
        typer.echo(f"{v:>8}{cells}")
    flag = "  LUCKY SPIKE" if res.spike else ""
    typer.echo(f"chosen cell *  smoothness {res.smoothness:.2f}{flag}  cells {res.n_cells}")


def _priors(config: Path) -> dict[str, float]:
    import yaml

    p = config.parent / "strategies.yaml"
    if not p.is_file():
        return {}
    raw = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("strategies", {})
    return {k: float(v["prior"]) for k, v in raw.items() if isinstance(v, dict) and "prior" in v}


def format_board(res: object) -> str:
    from yourtradinghelp.scan import ScanResult

    assert isinstance(res, ScanResult)
    lines = [
        f"scan {res.scan_id}  profile={res.profile_id}  bar close {res.bar_close_ts:%Y-%m-%d %H:%M} UTC"
    ]
    lines.append(
        f"{'symbol':9}{'action':8}{'score':>7}{'conf':>7}  {'regime':11}votes (BUY/HOLD/SELL)"
    )
    for s in sorted(res.signals, key=lambda x: x.symbol):
        v = [x.action for x in s.votes]
        lines.append(
            f"{s.symbol:9}{s.action:8}{s.score:7.2f}{s.confidence:7.2f}  {s.regime:11}{v.count('BUY')}/{v.count('HOLD')}/{v.count('SELL')}"
        )
    for c in res.changes:
        lines.append(
            f"changed: {c['symbol']} {c['from']} -> {c['to']} (confidence {c['confidence']:.2f})"
        )
    if res.baseline:
        lines.append("first scan of this profile: silent baseline, no change alerts")
    for k, why in res.skipped.items():
        lines.append(f"skipped {k}: {why}")
    return "\n".join(lines)


@app.command()
def scan(
    explain: Annotated[
        bool, typer.Option("--explain", help="Write a brief per signal and send alerts")
    ] = False,
    profile: Annotated[str | None, typer.Option("--profile")] = None,
    symbols: Annotated[str | None, typer.Option("--symbols")] = None,
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """Run the pipeline (regime + combiner) for the given or all active profiles."""
    from yourtradinghelp.profiles.loader import load_profiles

    cfg, inst, data_dir = _load(config)
    try:
        profiles = load_profiles(config.parent / "profiles.yaml")
        ids = [profile] if profile else cfg.profiles.active
        for pid in ids:
            if pid not in profiles:
                raise _fail(f"unknown profile {pid!r}; known: {sorted(profiles)}")
    except ConfigError as e:
        raise _fail(str(e)) from e
    syms = [s.strip() for s in symbols.split(",") if s.strip()] if symbols else None
    from yourtradinghelp.data.lock import is_locked

    if is_locked(data_dir):
        from yourtradinghelp.cli_w9 import call_engine

        for pid in ids:
            job = _delegate(
                data_dir, "/scan", {"profile": pid, "symbols": syms, "explain": explain}
            )
            res = call_engine(data_dir, "GET", f"/scans/{job['result_ref']}") if job else {}
            typer.echo(f"scan {res.get('scan_id')}  profile={pid}  bar={res.get('bar_close_ts')}")
            for s in res.get("signals", []):
                typer.echo(
                    f"{s['symbol']:10}{s['action']:6}conf={s['confidence']:.2f}  regime={s['regime']}"
                )
            typer.echo("")
        return
    with _open_store(data_dir) as st:
        for pid in ids:
            pr = profiles[pid]
            fetch_before_scan(
                st, cfg, inst, syms or pr.watchlist or cfg.watchlist, pr.timeframe, typer.echo
            )
            try:
                from yourtradinghelp.cli_w3 import run_scan_cli

                out = run_scan_cli(st, cfg, config, pr, syms, explain)
                res = out.scan
            except (ValueError, ConfigError, NotImplementedError) as e:
                raise _fail(str(e), 1) from e
            typer.echo(format_board(res) + "\n")


@app.command()
def schedule(
    config: ConfigOpt = DEFAULT_CONFIG, count: Annotated[int, typer.Option("--count")] = 3
) -> None:
    """Next scan instants of each active profile, in UTC and local time."""
    from yourtradinghelp.profiles.loader import load_profiles
    from yourtradinghelp.scan import local_text, next_scan_instants

    cfg, _inst, _dd = _load(config)
    try:
        profiles = load_profiles(config.parent / "profiles.yaml")
        for pid in cfg.profiles.active:
            typer.echo(
                f"{pid}  (close_ts + scan_delay_min {cfg.schedule.scan_delay_min}"
                + (
                    f", override {cfg.schedule.scan_time} {cfg.schedule.timezone}"
                    if cfg.schedule.scan_time
                    else ""
                )
                + ")"
            )
            for close, inst in next_scan_instants(profiles[pid], cfg, datetime.now(UTC), count):
                typer.echo(
                    f"  bar closes {close:%Y-%m-%d %H:%M} UTC -> scan {inst:%Y-%m-%d %H:%M} UTC = {local_text(inst, cfg.schedule.timezone)}"
                )
    except (ConfigError, NotImplementedError, KeyError) as e:
        raise _fail(str(e)) from e


@app.command()
def demo(
    config: ConfigOpt = DEFAULT_CONFIG,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Default: <data>/demo")
    ] = None,
) -> None:
    """Offline end to end: synthetic data -> scan -> backtest. No network, no keys."""
    from yourtradinghelp.demo import run_demo

    cfg, inst, base = _load(config)
    try:
        run_demo(cfg, inst, config.parent, data_dir or base / "demo", echo=typer.echo)
    except EngineBusy as e:
        raise _fail(str(e), 3) from e
    except (ValueError, ConfigError, NotImplementedError) as e:
        raise _fail(str(e), 1) from e


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8000,
    scheduler: Annotated[
        bool, typer.Option("--scheduler/--no-scheduler", help="Scan each profile at close + delay")
    ] = True,
    config: ConfigOpt = DEFAULT_CONFIG,
    web_dir: Annotated[Path | None, typer.Option(hidden=True)] = None,
    open_browser: Annotated[bool, typer.Option(hidden=True)] = False,
) -> None:
    """Start the engine (REST + WebSocket + scheduler) on loopback. Prints the per-run token."""
    import ipaddress
    import secrets as _secrets

    import uvicorn

    from yourtradinghelp.api.main import create_app

    cfg, _inst, data_dir = _load(config)
    try:
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        raise _fail(
            "the engine binds to loopback only (hosted mode with login and HTTPS arrives in Week 5)"
        )
    token = _secrets.token_urlsafe(32)
    typer.echo(f"YourTradingHelp engine on http://{host}:{port}  (config mode: {cfg.app.mode})")
    typer.echo(f"token: {token}   (send as 'Authorization: Bearer <token>'; /health needs none)")
    if web_dir is not None:
        typer.echo(f"app:   http://{host}:{port}/#token={token}")
        if not (web_dir / "index.html").is_file():
            typer.echo(f"note: {web_dir} is not built; the engine will say so on that page")
        if open_browser:
            import threading
            import webbrowser

            threading.Timer(1.5, webbrowser.open, [f"http://{host}:{port}/#token={token}"]).start()
    try:
        uvicorn.run(
            create_app(
                data_dir, config, token=token, port=port, scheduler=scheduler,
                load_env_file=True, web_dir=web_dir,
            ),
            host=host,
            port=port,
            log_level="warning",
        )  # fmt: skip
    except EngineBusy as e:
        raise _fail(str(e), 3) from e


@app.command()
def ui(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8000,
    scheduler: Annotated[bool, typer.Option("--scheduler/--no-scheduler")] = True,
    open_browser: Annotated[bool, typer.Option("--open/--no-open")] = True,
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """Start the engine and serve the built web app (`web/dist`) at http://127.0.0.1:8000."""
    serve(host, port, scheduler, config, web_dir=config.resolve().parent.parent / "web" / "dist",
          open_browser=open_browser)  # fmt: skip


@app.command()
def openapi(
    out: Annotated[Path, typer.Option("--out")] = Path("web/openapi.json"),
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """Write the OpenAPI schema (the source of the app's generated TypeScript types)."""
    from yourtradinghelp.api.schema import write_schema

    _cfg, _inst, data_dir = _load(config)
    write_schema(out, data_dir, config)
    typer.echo(f"wrote {out}")


strategies_app = typer.Typer(help="Strategy registry")
indicators_app = typer.Typer(help="Indicator library")
app.add_typer(strategies_app, name="strategies")
app.add_typer(indicators_app, name="indicators")


@strategies_app.command("list")
def strategies_list() -> None:
    """List registered strategies, families and parameters."""
    from yourtradinghelp.strategies.registry import list_strategies

    for c in list_strategies():
        params = ", ".join(f"{k}={f.default}" for k, f in c.params_model.model_fields.items())
        typer.echo(f"{c.id:14} {c.family:10} {params}")


@indicators_app.command("list")
def indicators_list(
    pack: Annotated[str | None, typer.Option("--pack")] = None,
    category: Annotated[str | None, typer.Option("--category")] = None,
) -> None:
    """List indicators with pack, outputs, causal flag and source (`yth indicators`)."""
    from yourtradinghelp.features.registry import list_indicators

    for c in list_indicators(pack, category):
        typer.echo(
            f"{c.id:13} {c.pack:6} {c.category:11} causal={c.causal!s:5} {','.join(c.outputs):28} {c.reference}"
        )


from yourtradinghelp import cli_w3  # noqa: E402

cli_w3.register(app)

from yourtradinghelp import cli_w5  # noqa: E402

cli_w5.register(app)

from yourtradinghelp import cli_w8, cli_w9  # noqa: E402

cli_w8.register(app)
cli_w9.register(app)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
