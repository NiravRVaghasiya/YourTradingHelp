"""Backup and restore of the DuckDB file."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from yourtradinghelp.data.lock import EngineBusy
from yourtradinghelp.data.store import Store
from yourtradinghelp.ops import RestoreError, list_backups, make_backup, restore_backup


def test_backup_while_open_keeps_seven_and_restore_brings_data_back(tmp_path: Path) -> None:
    data = tmp_path / "data"
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    with Store.open(data) as st:
        st.execute("INSERT INTO meta VALUES ('probe', 'one')")
        first = make_backup(st, data, now=t0)
        for i in range(1, 9):
            make_backup(st, data, now=t0 + timedelta(minutes=i))
        st.execute("UPDATE meta SET value = 'two' WHERE key = 'probe'")
    names = list_backups(data)
    assert len(names) == 7 and first not in names  # oldest pruned
    with pytest.raises(EngineBusy), Store.open(data):
        restore_backup(data, names[0])  # an engine holds the lock
    kept = restore_backup(data, names[0])
    assert kept.name.endswith(".before-restore") and kept.exists()
    with Store.open(data) as st:
        assert st.query_one("SELECT value FROM meta WHERE key = 'probe'") == ("one",)


def test_restore_refuses_a_file_that_is_not_a_database(tmp_path: Path) -> None:
    bad = tmp_path / "x.duckdb"
    bad.write_text("not a database", encoding="utf-8")
    with Store.open(tmp_path / "data"):
        pass
    with pytest.raises(RestoreError):
        restore_backup(tmp_path / "data", bad)
