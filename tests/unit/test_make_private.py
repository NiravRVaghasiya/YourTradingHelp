"""`make_private`: secret files (cli.token, auth.json, .env) readable by their owner only."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

from yourtradinghelp.api.config_io import make_private


def test_owner_only_and_still_writable(tmp_path: Path) -> None:
    p = tmp_path / "cli.token"
    p.touch()
    make_private(p)
    p.write_text("secret", encoding="utf-8")  # the owner can still write it
    assert p.read_text(encoding="utf-8") == "secret"
    if os.name == "nt":
        out = subprocess.run(["icacls", str(p)], capture_output=True, text=True).stdout
        me = subprocess.run(["whoami"], capture_output=True, text=True).stdout.strip().lower()
        entries = [
            line.replace(str(p), "").strip().lower() for line in out.splitlines() if ":(" in line
        ]
        assert entries == [f"{me}:(f)"], entries
    else:
        assert stat.S_IMODE(p.stat().st_mode) == 0o600
