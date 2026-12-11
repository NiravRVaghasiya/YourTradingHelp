"""Engine lock: DuckDB admits one writer process (spec 8.1).

The holder takes an OS file lock on `engine.lock` in the data directory and writes its pid,
port and token hash after the locked byte. The OS drops the lock when the process dies, so a
stale file without a lock holder does not count. Callers decide by the lock, never by `/health`.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path
from typing import IO, Any

_INFO_OFFSET = 64


class EngineBusy(RuntimeError):
    """Another process holds the engine lock."""

    def __init__(self, info: dict[str, Any] | None) -> None:
        self.info = info or {}
        pid = self.info.get("pid", "unknown")
        super().__init__(
            f"engine lock is held by pid {pid}; data commands must not open the database"
        )


def _try_lock(fh: IO[bytes]) -> bool:
    try:
        if sys.platform == "win32":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(fh: IO[bytes]) -> None:
    if sys.platform == "win32":
        import msvcrt

        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def read_holder(data_dir: Path) -> dict[str, Any] | None:
    """Info written by the lock holder (may be stale if nobody holds the lock)."""
    p = data_dir / "engine.lock"
    try:
        # the OS lock covers byte 0 only (mandatory on Windows), so read past it
        with open(p, "rb") as fh:
            fh.seek(_INFO_OFFSET)
            raw = fh.read().rstrip(b"\x00").decode("utf-8")
        return json.loads(raw) if raw else None
    except (OSError, ValueError):
        return None


class EngineLock:
    def __init__(self, data_dir: Path) -> None:
        self.path = data_dir / "engine.lock"
        self._fh: IO[bytes] | None = None

    def acquire(self, port: int | None = None, token_hash: str | None = None) -> None:
        if self._fh is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+b")  # noqa: SIM115 - held for the process lifetime
        if fh.seek(0, os.SEEK_END) == 0:
            fh.write(b"\x00" * _INFO_OFFSET)
            fh.flush()
        if not _try_lock(fh):
            fh.close()
            raise EngineBusy(read_holder(self.path.parent))
        info = json.dumps({"pid": os.getpid(), "port": port, "token_hash": token_hash}).encode()
        fh.seek(_INFO_OFFSET)
        fh.truncate(_INFO_OFFSET)
        fh.write(info)
        fh.flush()
        self._fh = fh

    def release(self) -> None:
        if self._fh is None:
            return
        with contextlib.suppress(OSError):
            _unlock(self._fh)
        self._fh.close()
        self._fh = None

    @property
    def held(self) -> bool:
        return self._fh is not None


def is_locked(data_dir: Path) -> bool:
    """True when some process holds the lock (a stale file does not count)."""
    probe = EngineLock(data_dir)
    try:
        probe.acquire()
    except EngineBusy:
        return True
    probe.release()
    return False
