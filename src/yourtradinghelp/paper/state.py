"""Persistent paper state: kill switch, broker error count, events (spec 6.10, section 7).

`paper_state` has one row per (broker, profile) plus a broker-wide row with profile_id `*`.
A trip writes the `*` row and a row for every profile of the broker, so one account has one
switch. `kill.flag` in the data directory mirrors it for the CLI (section 8.1); it is removed
only by a successful reset.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from yourtradinghelp.core.ids import canonical_json
from yourtradinghelp.data.store import naive_utc

ACCOUNT = "*"
KILL_FLAG = "kill.flag"


def kill_flag_path(data_dir: Path) -> Path:
    return Path(data_dir) / KILL_FLAG


def write_kill_flag(data_dir: Path, reason: str, broker: str = "") -> None:
    p = kill_flag_path(data_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = {"reason": reason, "broker": broker, "ts": datetime.now(UTC).isoformat()}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc), encoding="utf-8")
    tmp.replace(p)


def read_kill_flag(data_dir: Path) -> dict[str, Any] | None:
    p = kill_flag_path(data_dir)
    if not p.exists():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {"reason": "kill.flag"}
    except (OSError, ValueError):
        return {"reason": "kill.flag (unreadable)"}


def remove_kill_flag(data_dir: Path) -> None:
    kill_flag_path(data_dir).unlink(missing_ok=True)


class PaperState:
    def __init__(self, store: Any, data_dir: Path, broker: str) -> None:
        self.store, self.data_dir, self.broker = store, Path(data_dir), broker

    # ---- kill switch ---------------------------------------------------------------
    def _row(self, profile_id: str) -> tuple[Any, ...] | None:
        row: tuple[Any, ...] | None = self.store.query_one(
            "SELECT kill_tripped, kill_reason, broker_errors FROM paper_state "
            "WHERE broker=? AND profile_id=?",
            [self.broker, profile_id],
        )
        return row

    def is_tripped(self, profile_id: str | None = None) -> bool:
        if read_kill_flag(self.data_dir) is not None:
            return True
        for pid in (ACCOUNT, profile_id) if profile_id else (ACCOUNT,):
            r = self._row(pid)
            if r and r[0]:
                return True
        return False

    def reason(self) -> str | None:
        flag = read_kill_flag(self.data_dir)
        r = self._row(ACCOUNT)
        if r and r[0]:
            return str(r[1])
        return str(flag.get("reason")) if flag else None

    def trip(self, reason: str, profile_ids: list[str]) -> None:
        """Write `kill_tripped` first (file, then database). Cancel and flatten come after."""
        write_kill_flag(self.data_dir, reason, self.broker)
        now = naive_utc(datetime.now(UTC))
        for pid in (ACCOUNT, *profile_ids):
            self.store.execute(
                "DELETE FROM paper_state WHERE broker=? AND profile_id=?", [self.broker, pid]
            )
            prev = self._errors(pid)
            self.store.execute(
                "INSERT INTO paper_state (broker, profile_id, kill_tripped, kill_reason, "
                "kill_ts, broker_errors) VALUES (?,?,TRUE,?,?,?)",
                [self.broker, pid, reason, now, prev],
            )
        self.event("kill", {"reason": reason, "broker": self.broker, "profiles": profile_ids})

    def reset(self, by: str, profile_ids: list[str]) -> None:
        now = naive_utc(datetime.now(UTC))
        for pid in (ACCOUNT, *profile_ids):
            self.store.execute(
                "DELETE FROM paper_state WHERE broker=? AND profile_id=?", [self.broker, pid]
            )
            self.store.execute(
                "INSERT INTO paper_state (broker, profile_id, kill_tripped, broker_errors, "
                "reset_by, reset_ts) VALUES (?,?,FALSE,0,?,?)",
                [self.broker, pid, by, now],
            )
        remove_kill_flag(self.data_dir)

    # ---- consecutive broker errors (whole account, survives restarts) -----------------
    def _errors(self, pid: str = ACCOUNT) -> int:
        r = self._row(pid)
        return int(r[2] or 0) if r else 0

    def broker_errors(self) -> int:
        return self._errors()

    def set_errors(self, n: int) -> None:
        r = self._row(ACCOUNT)
        if r is None:
            self.store.execute(
                "INSERT INTO paper_state (broker, profile_id, kill_tripped, broker_errors) "
                "VALUES (?,?,FALSE,?)",
                [self.broker, ACCOUNT, n],
            )
        else:
            self.store.execute(
                "UPDATE paper_state SET broker_errors=? WHERE broker=? AND profile_id=?",
                [n, self.broker, ACCOUNT],
            )

    # ---- events -----------------------------------------------------------------------
    def event(self, kind: str, detail: dict[str, Any]) -> None:
        self.store.execute(
            'INSERT INTO paper_events (ts, "type", detail) VALUES (?,?,?)',
            [naive_utc(datetime.now(UTC)), kind, canonical_json(detail)],
        )

    def events(self, limit: int = 100) -> list[dict[str, Any]]:
        df = self.store.query_df(
            'SELECT ts, "type", detail FROM paper_events ORDER BY ts DESC LIMIT ?', [limit]
        )
        return [
            {"ts": pd.Timestamp(r["ts"]).strftime("%Y-%m-%dT%H:%M:%SZ"), "type": r["type"],
             "detail": json.loads(r["detail"])}
            for _, r in df.iterrows()
        ]  # fmt: skip
