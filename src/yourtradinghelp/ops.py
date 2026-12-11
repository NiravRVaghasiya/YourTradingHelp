"""Backups and restore of the DuckDB file (spec 8.5 data safety, 8.6 backups).

A backup is a consistent copy made by DuckDB itself (`COPY FROM DATABASE`), so it is safe while
the engine runs; a plain file copy of an open database is not. Backups live in `backups/` next to
the data folder, newest 7 kept. Restore needs the engine stopped (it takes the engine lock) and
keeps the replaced file as `<name>.before-restore`.
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from yourtradinghelp.data.store import Store

KEEP = 7
PREFIX = "yourtradinghelp-"


class RestoreError(RuntimeError):
    pass


def backups_dir(data_dir: Path) -> Path:
    return data_dir.parent / "backups"


def list_backups(data_dir: Path) -> list[Path]:
    d = backups_dir(data_dir)
    return sorted(d.glob(f"{PREFIX}*.duckdb")) if d.is_dir() else []


def make_backup(
    store: Store, data_dir: Path, *, now: datetime | None = None, keep: int = KEEP
) -> Path:
    """Write `backups/yourtradinghelp-<UTC stamp>.duckdb` through the open store, then prune."""
    d = backups_dir(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%S%fZ")
    dest = d / f"{PREFIX}{stamp}.duckdb"
    store.execute("CHECKPOINT")
    store.execute(f"ATTACH '{dest.as_posix()}' AS bk")
    try:
        name = store.query_one("SELECT current_database()")[0]  # type: ignore[index]
        store.execute(f'COPY FROM DATABASE "{name}" TO bk')
    finally:
        store.execute("DETACH bk")
    for old in list_backups(data_dir)[:-keep]:
        old.unlink(missing_ok=True)
    return dest


def restore_backup(data_dir: Path, backup: Path) -> Path:
    """Replace the live database with `backup`. Raises EngineBusy when an engine is running."""
    try:
        duckdb.connect(str(backup), read_only=True).close()  # must open as a DuckDB file
    except duckdb.Error as e:
        raise RestoreError(f"{backup} is not a readable DuckDB backup: {e}") from e
    with Store.open(data_dir) as st:  # takes the engine lock: refuses while an engine runs
        live = st.path
    kept = live.with_name(live.name + ".before-restore")
    if live.exists():
        shutil.move(str(live), str(kept))
    wal = live.with_name(live.name + ".wal")
    wal.unlink(missing_ok=True)
    shutil.copy2(backup, live)
    return kept
