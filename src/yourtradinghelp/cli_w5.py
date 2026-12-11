"""Week 5 CLI commands: fetch-context, import-xtb (registered onto the main app)."""

from __future__ import annotations

import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated

import typer

DEFAULT_CONFIG = Path("config/yourtradinghelp.yaml")
ConfigOpt = Annotated[Path, typer.Option("--config", help="Path to yourtradinghelp.yaml")]


def register(app: typer.Typer) -> None:
    from yourtradinghelp.cli import _fail, _load, _open_store, make_adapter

    @app.command("fetch-context")
    def fetch_context(
        days: Annotated[int, typer.Option("--days", help="History to fetch")] = 400,
        shiller: Annotated[
            Path | None, typer.Option("--shiller", help="CSV of Shiller's sheet (Date, CAPE)")
        ] = None,
        config: ConfigOpt = DEFAULT_CONFIG,
    ) -> None:
        """VIX and VIX3M from Yahoo, and the FRED series when FRED_API_KEY is set."""
        from yourtradinghelp.data.base import AdapterError
        from yourtradinghelp.data.context import VIX_TERM, fetch_fred, fetch_vix

        cfg, _inst, data_dir = _load(config)
        end = date.today()
        start = end - timedelta(days=days)
        with _open_store(data_dir) as st:
            if cfg.context.get("vix", True):
                try:
                    done = fetch_vix(
                        st,
                        make_adapter("yahoo"),
                        start,
                        end,
                        now=datetime.now(UTC),
                        series=VIX_TERM,
                    )
                    typer.echo(f"VIX/VIX3M rows: {done}")
                except (AdapterError, ImportError) as e:
                    typer.echo(f"VIX not fetched: {e}", err=True)
            fred = cfg.context.get("fred") or {}
            key = os.environ.get("FRED_API_KEY")
            if fred.get("enabled") and key:
                done = fetch_fred(
                    st, fred.get("series", []), key, start,
                    lag_days=int(fred.get("release_lag_days", 1)),
                )  # fmt: skip
                typer.echo(f"FRED rows: {done}")
            else:
                typer.echo("FRED skipped (needs context.fred.enabled and FRED_API_KEY)")
            if fred.get("enabled") and key:
                from yourtradinghelp.data.market_context import fetch_rates

                typer.echo(f"FX interest rates: {fetch_rates(st, key, start)}")
            if shiller is not None:
                from yourtradinghelp.data.shiller import store_shiller

                typer.echo(
                    f"Shiller CAPE rows: {store_shiller(st, shiller.read_text(encoding='utf-8'))}"
                )

    @app.command("import-context")
    def import_context(
        kind: Annotated[str, typer.Argument(help="earnings, form4, short-interest, cot, ...")],
        file: Path,
        symbol: Annotated[str | None, typer.Option("--symbol")] = None,
        accepted: Annotated[
            str | None, typer.Option("--accepted", help="form4: acceptance time (UTC)")
        ] = None,
        config: ConfigOpt = DEFAULT_CONFIG,
    ) -> None:
        """Store a downloaded market-pack file (EDGAR, FINRA, CFTC, EIA, ccxt history)."""
        from yourtradinghelp.data.market_context import KINDS, import_market_file

        _cfg, _inst, data_dir = _load(config)
        if kind not in KINDS:
            raise _fail(f"unknown kind {kind!r}; known: {', '.join(KINDS)}")
        if not file.is_file():
            raise _fail(f"{file} not found")
        with _open_store(data_dir) as st:
            try:
                n = import_market_file(
                    st, kind, file.read_text(encoding="utf-8-sig"), symbol, accepted
                )
            except (ValueError, KeyError, OSError) as e:
                raise _fail(f"{kind}: {e}") from e
        typer.echo(f"{kind}: {n} rows stored")

    @app.command("set-password")
    def set_password_cmd(
        totp: Annotated[bool, typer.Option("--totp", help="Also create a TOTP secret")] = False,
        data_dir_opt: Annotated[Path | None, typer.Option("--data-dir")] = None,
        config: ConfigOpt = DEFAULT_CONFIG,
    ) -> None:
        """Set the hosted-mode login password (prompted, never on the command line)."""
        from yourtradinghelp.api.auth import set_password

        _cfg, _inst, data_dir = _load(config)
        data_dir = data_dir_opt or data_dir
        pw = typer.prompt("New password", hide_input=True, confirmation_prompt=True)
        try:
            secret = set_password(data_dir, pw, totp=totp)
        except ValueError as e:
            raise _fail(str(e)) from e
        typer.echo("password stored (scrypt hash) in the data folder")
        if secret:
            typer.echo(f"TOTP secret (add it to your authenticator app, shown once): {secret}")

    @app.command()
    def backup(
        data_dir_opt: Annotated[Path | None, typer.Option("--data-dir")] = None,
        config: ConfigOpt = DEFAULT_CONFIG,
    ) -> None:
        """Back up the database to backups/ (keeps the newest 7)."""
        from yourtradinghelp.ops import make_backup

        _cfg, _inst, data_dir = _load(config)
        data_dir = data_dir_opt or data_dir
        with _open_store(data_dir) as st:
            typer.echo(f"wrote {make_backup(st, data_dir)}")

    @app.command()
    def restore(file: Path, config: ConfigOpt = DEFAULT_CONFIG) -> None:
        """Replace the database with a backup (the engine must be stopped)."""
        from yourtradinghelp.data.lock import EngineBusy
        from yourtradinghelp.ops import RestoreError, restore_backup

        _cfg, _inst, data_dir = _load(config)
        try:
            kept = restore_backup(data_dir, file)
        except (RestoreError, EngineBusy) as e:
            raise _fail(str(e)) from e
        typer.echo(f"restored; the previous database is kept as {kept}")

    @app.command("import-xtb")
    def import_xtb(
        file: Path,
        dry_run: Annotated[
            bool, typer.Option("--dry-run", help="Parse and show, store nothing")
        ] = False,
        config: ConfigOpt = DEFAULT_CONFIG,
    ) -> None:
        """Import your XTB trade history into user_trades (shown on the chart only)."""
        from yourtradinghelp.data.xtb_csv import XtbImportError, import_trades, parse_xtb_csv

        cfg, _inst, data_dir = _load(config)
        if not file.is_file():
            raise _fail(f"{file} not found")
        xtb = cfg.xtb or {}
        try:
            df = parse_xtb_csv(
                file.read_text(encoding="utf-8-sig"), xtb.get("column_map"), xtb.get("symbol_map")
            )
        except XtbImportError as e:
            raise _fail(str(e)) from e
        typer.echo(f"{len(df)} trade rows for {sorted(set(df['symbol']))}")
        if dry_run:
            typer.echo(df.drop(columns="raw").head(10).to_string(index=False))
            return
        with _open_store(data_dir) as st:
            typer.echo(f"added {import_trades(st, df)} new rows")
