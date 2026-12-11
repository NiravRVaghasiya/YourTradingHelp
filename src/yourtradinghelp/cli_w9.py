"""Week 9 CLI: `yth paper start|stop|status|kill|reset` (spec 8.1).

Engine lock rule (spec 8.1): the CLI decides by the OS lock on `engine.lock`, never by `/health`.
With a lock holder the command goes through the engine's API with `cli.token`; with no holder it
opens the database itself. `paper kill` also works when the engine is hung or dead: it writes
`kill.flag` first, flattens at the broker without the database, then records the state through
the engine (or directly when nobody holds the lock, or at the next start from the flag).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Annotated, Any

import typer

DEFAULT_CONFIG = Path("config/yourtradinghelp.yaml")
ConfigOpt = Annotated[Path, typer.Option("--config", help="Path to yourtradinghelp.yaml")]
BrokerOpt = Annotated[str | None, typer.Option("--broker", help="local | alpaca_paper")]
API_TIMEOUT_S = 10.0


def call_engine(
    data_dir: Path, method: str, path: str, body: dict[str, Any] | None = None,
    timeout: float = API_TIMEOUT_S,
) -> Any:  # fmt: skip
    """One request to the lock holder's API with the CLI token. Raises OSError when it does not
    answer (a hung engine) so the caller can fall back."""
    from yourtradinghelp.data.lock import read_holder

    info = read_holder(data_dir) or {}
    port = info.get("port")
    tok_file = data_dir / "cli.token"
    if not port or not tok_file.exists():
        raise OSError("the engine did not publish a port or a CLI token")
    req = urllib.request.Request(  # noqa: S310 - loopback only
        f"http://127.0.0.1:{int(port)}/api/v1{path}",
        data=json.dumps(body or {}).encode() if method != "GET" else None, method=method,
        headers={"Authorization": f"Bearer {tok_file.read_text(encoding='utf-8').strip()}",
                 "Content-Type": "application/json"},
    )  # fmt: skip
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
            return json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        raise typer.BadParameter(
            f"engine answered {e.code}: {e.read()[:300].decode('utf-8', 'replace')}"
        ) from e
    except TimeoutError as e:
        raise OSError(f"the engine did not answer within {timeout:.0f} s") from e


def register(app: typer.Typer) -> None:
    from yourtradinghelp.cli import _fail, _load, _open_store, indicators_app

    @indicators_app.command("score")
    def indicators_score(
        symbol: Annotated[str | None, typer.Argument(help="Symbol, or use --watchlist")] = None,
        watchlist: Annotated[bool, typer.Option("--watchlist")] = False,
        profile: Annotated[str | None, typer.Option("--profile")] = None,
        top: Annotated[int, typer.Option("--top")] = 15,
        config: ConfigOpt = DEFAULT_CONFIG,
    ) -> None:
        """Indicator scorecard (spec 6.2.5): IC, hit rate, stability, uniqueness; validation slice."""
        from yourtradinghelp.features.scorecard import compute_scorecard
        from yourtradinghelp.profiles.loader import load_profiles

        if not symbol and not watchlist:
            raise _fail("give a SYMBOL or --watchlist")
        cfg, _inst, data_dir = _load(config)
        profiles = load_profiles(config.parent / "profiles.yaml")
        pid = profile or cfg.profiles.active[0]
        if pid not in profiles:
            raise _fail(f"unknown profile {pid!r}; known: {sorted(profiles)}")
        syms = [symbol.upper()] if symbol else (profiles[pid].watchlist or cfg.watchlist)
        with _open_store(data_dir) as st:
            for s in syms:
                try:
                    res = compute_scorecard(st, cfg, profiles[pid], s)
                except ValueError as e:
                    typer.echo(f"{s}: {e}", err=True)
                    continue
                df = res["rows"]
                typer.echo(
                    f"{s}  profile={pid}  slice={res['slice']} (split {res['split_date']})  "
                    f"{res['n_trials']} cells tested; by luck alone the best |IC| is about {res['expected_best_ic']:.3f}"
                )
                typer.echo(f"{'output':28}{'h':>3}{'IC':>8}{'hit':>7}{'stab':>7}{'uniq':>8}")
                best = df.reindex(df["ic"].abs().sort_values(ascending=False).index).head(top)
                for r in best.itertuples():
                    typer.echo(
                        f"{r.output:28}{r.horizon:3d}{r.ic:8.3f}{r.hit_rate:7.2f}{r.stability:7.2f}{r.uniqueness:8.3f}"
                    )

    paper_app = typer.Typer(help="Paper trading (simulated orders only, spec 6.10)")
    app.add_typer(paper_app, name="paper")

    def _setup(config: Path, broker: str | None) -> tuple[Any, Any, Any, Path]:
        from yourtradinghelp.profiles.loader import load_profiles

        cfg, inst, data_dir = _load(config)
        if broker:
            if broker not in ("local", "alpaca_paper"):
                raise _fail(f"unknown broker {broker!r}; use local or alpaca_paper")
            cfg = cfg.model_copy(update={"paper": cfg.paper.model_copy(update={"broker": broker})})
        return cfg, load_profiles(config.parent / "profiles.yaml"), inst, data_dir

    def _holder(data_dir: Path) -> dict[str, Any] | None:
        from yourtradinghelp.data.lock import is_locked, read_holder

        return (read_holder(data_dir) or {"pid": "unknown"}) if is_locked(data_dir) else None

    def _via_engine(
        data_dir: Path,
        holder: dict[str, Any],
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
    ) -> Any:
        try:
            return call_engine(data_dir, method, path, body)
        except OSError as e:
            raise _fail(
                f"the engine (pid {holder.get('pid')}) holds the lock but does not answer: {e}. "
                "Data commands never open the database while it is held", 3,
            ) from e  # fmt: skip

    def _engine_for(cfg: Any, profiles: Any, inst: Any, data_dir: Path, store: Any) -> Any:
        from yourtradinghelp.paper.engine import PaperEngine
        from yourtradinghelp.paper.factory import make_broker

        br = make_broker(cfg, profiles, inst, data_dir, store)
        if br is None:
            raise _fail("no Alpaca paper keys: set ALPACA_KEY_ID and ALPACA_SECRET (paper keys)")
        return PaperEngine(store, cfg, profiles, br, data_dir, notify=lambda t: typer.echo(t))

    def _show(st: dict[str, Any]) -> None:
        typer.echo(
            f"paper  broker={st['broker']}  enabled={st['enabled']}  running={st['running']}  "
            f"kill={'TRIPPED: ' + str(st['kill_reason']) if st['tripped'] else 'clear'}"
        )
        a = st.get("account") or {}
        if "equity" in a:
            typer.echo(f"account equity {a['equity']:.2f}  cash {a['cash']:.2f}")
        lim = st["limits"]
        typer.echo(
            f"orders today {lim['orders_today']}/{lim['max_orders_per_day']}  positions "
            f"{lim['open_positions']}/{lim['max_open_positions']}  daily loss {lim['daily_loss']:.2%} "
            f"(limit {lim['max_daily_loss']:.2%})  broker errors {st['broker_errors']}/{lim['max_broker_errors']}"
        )

    @paper_app.command("status")
    def status_cmd(config: ConfigOpt = DEFAULT_CONFIG, broker: BrokerOpt = None) -> None:
        """Account, session, kill switch and the limits left today."""
        cfg, profiles, inst, data_dir = _setup(config, broker)
        holder = _holder(data_dir)
        if holder:
            _show(_via_engine(data_dir, holder, "GET", "/paper/status"))
            return
        with _open_store(data_dir) as st:
            _show(_engine_for(cfg, profiles, inst, data_dir, st).status())

    @paper_app.command("start")
    def start_cmd(config: ConfigOpt = DEFAULT_CONFIG, broker: BrokerOpt = None) -> None:
        """Start the paper session. In a running engine it stays on; without an engine this runs
        one catch-up cycle (latest scan of each paper profile) and exits."""
        cfg, profiles, inst, data_dir = _setup(config, broker)
        holder = _holder(data_dir)
        if holder:
            _show(_via_engine(data_dir, holder, "POST", "/paper/start"))
            return
        from yourtradinghelp.paper.types import PaperGuardError

        with _open_store(data_dir) as st:
            eng = _engine_for(cfg, profiles, inst, data_dir, st)
            try:
                eng.start()
            except PaperGuardError as e:
                raise _fail(str(e), 1) from e
            for p in eng.paper_profiles:
                r = st.query_one(
                    "SELECT scan_id FROM scans WHERE profile_id=? AND status='done' "
                    "ORDER BY bar_close_ts DESC LIMIT 1",
                    [p.id],
                )
                if r:
                    out = eng.after_scan(p.id, str(r[0]))
                    typer.echo(f"{p.id}: {out}")
            eng.sync()
            _show(eng.status())

    @paper_app.command("stop")
    def stop_cmd(config: ConfigOpt = DEFAULT_CONFIG, broker: BrokerOpt = None) -> None:
        """Stop sending orders (positions stay; use `paper kill` to flatten)."""
        _cfg, _profiles, _inst, data_dir = _setup(config, broker)
        holder = _holder(data_dir)
        if holder:
            _show(_via_engine(data_dir, holder, "POST", "/paper/stop"))
        else:
            typer.echo("no engine is running, so no paper session is running")

    @paper_app.command("kill")
    def kill_cmd(
        config: ConfigOpt = DEFAULT_CONFIG, broker: BrokerOpt = None,
        reason: Annotated[str, typer.Option("--reason")] = "manual kill (CLI)",
    ) -> None:  # fmt: skip
        """Cancel every open order, flatten every position and block new orders."""
        from yourtradinghelp.paper.factory import kill_without_database

        cfg, profiles, inst, data_dir = _setup(config, broker)
        holder = _holder(data_dir)
        if holder:
            from yourtradinghelp.paper.state import write_kill_flag

            write_kill_flag(data_dir, reason, cfg.paper.broker)  # step 1, before anything else
            try:
                out = call_engine(data_dir, "POST", "/paper/kill", {"reason": reason})
                typer.echo(f"kill sent to the engine (pid {holder.get('pid')}): {out}")
                return
            except OSError as e:
                typer.echo(
                    f"the engine (pid {holder.get('pid')}) did not answer ({e}); flattening at the broker"
                )
            res = kill_without_database(cfg, profiles, inst, data_dir, reason)
            typer.echo(f"kill.flag written; {res}. The engine records the kill at its next start.")
            return
        res = kill_without_database(cfg, profiles, inst, data_dir, reason)
        with _open_store(data_dir) as st:  # step 3: no engine, so record it directly
            eng = _engine_for(cfg, profiles, inst, data_dir, st)
            eng.state.trip(reason, [p.id for p in eng.paper_profiles])
            eng.finish_kill()
        typer.echo(f"paper kill done: {res}")

    @paper_app.command("reset")
    def reset_cmd(
        config: ConfigOpt = DEFAULT_CONFIG, broker: BrokerOpt = None,
        by: Annotated[str, typer.Option("--by")] = "cli",
    ) -> None:  # fmt: skip
        """Clear a tripped kill switch (only when reconciliation passes and the account is flat)."""
        from yourtradinghelp.paper.types import PaperGuardError

        cfg, profiles, inst, data_dir = _setup(config, broker)
        holder = _holder(data_dir)
        if holder:
            _show(_via_engine(data_dir, holder, "POST", "/paper/reset", {"by": by}))
            return
        with _open_store(data_dir) as st:
            eng = _engine_for(cfg, profiles, inst, data_dir, st)
            try:
                eng.reset(by)
            except PaperGuardError as e:
                raise _fail(str(e), 1) from e
            _show(eng.status())
