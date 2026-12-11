"""Smoke test of the PyInstaller-built sidecar (spec 11.6): handshake, /health, 401, clean exit.

    python deploy/smoke_frozen.py            # dist/yourtradinghelp-engine/yourtradinghelp-engine.exe
    python deploy/smoke_frozen.py --source   # the same checks on `python -m yourtradinghelp.engine_main`

stderr goes to a file, never an undrained pipe: on Windows a full pipe blocks the engine's next
write (asyncio logs a ConnectionResetError per closed client socket) and it then never exits.
The Tauri shell does not pipe stderr, so it cannot hit this.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "dist" / "yourtradinghelp-engine" / "yourtradinghelp-engine.exe"
TOKEN = "desktop-token-0123456789abcdef"


def get(port: int, path: str, token: str | None = None, origin: str | None = None) -> int:
    h = {}
    if token:
        h["Authorization"] = f"Bearer {token}"
    if origin:
        h["Origin"] = origin
    try:
        with urllib.request.urlopen(
            urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=h), timeout=10
        ) as r:
            return int(r.status)
    except urllib.error.HTTPError as e:
        return e.code


def main() -> int:
    tmp = Path(tempfile.mkdtemp())
    cfg = tmp / "cfg"
    shutil.copytree(ROOT / "config", cfg)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    source = "--source" in sys.argv
    # the frozen engine is started exactly as the Tauri shell starts it: no config variable, so it
    # must find its bundled config; only a source run needs to be told where the config is
    env = {k: v for k, v in os.environ.items() if k != "YOURTRADINGHELP_DEFAULT_CONFIG"}
    if source:
        env["YOURTRADINGHELP_DEFAULT_CONFIG"] = str(cfg)
    prog = [sys.executable, "-m", "yourtradinghelp.engine_main"] if source else [str(EXE)]
    if os.environ.get("SMOKE_DIAG"):  # a wrapper script taking <log> then the engine args
        prog = [sys.executable, os.environ["SMOKE_DIAG"], str(tmp / "diag.log")]
    err_path = tmp / "engine.stderr.log"
    err = err_path.open("wb")
    t0 = time.time()
    p = subprocess.Popen(
        [
            *prog,
            "--mode",
            "desktop",
            "--port",
            str(port),
            "--data-dir",
            str(tmp / "data"),
            "--no-scheduler",
        ],  # fmt: skip
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=err,
        env=env,
    )
    assert p.stdin is not None
    p.stdin.write((json.dumps({"token": TOKEN, "keys": {"FRED_API_KEY": "k"}}) + "\n").encode())
    p.stdin.flush()
    took = None
    while time.time() - t0 < 60:
        if p.poll() is not None:
            break
        try:
            if get(port, "/health") == 200:
                took = time.time() - t0
                break
        except OSError:
            time.sleep(0.1)
    print("health_seconds", took)
    res = {}
    if took is not None:
        res = {
            "no_token": get(port, "/api/v1/status"),
            "bad_token": get(port, "/api/v1/status", "wrong-token-xxxxxxxxxxxxxxxxxxx"),
            "token": get(port, "/api/v1/status", TOKEN),
            "cors_tauri_localhost": get(port, "/health", origin="http://tauri.localhost"),
        }
    print(res)
    t1 = time.time()
    p.stdin.close()  # the shell's clean-shutdown signal
    try:
        code: int | str = p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        p.kill()
        code = "TIMEOUT"
    print("exit_code", code, "exit_seconds", round(time.time() - t1, 2))
    err.close()
    lock_free = True
    try:
        from yourtradinghelp.data.store import Store

        with Store.open(tmp / "data"):
            pass
    except Exception as e:  # noqa: BLE001
        lock_free = False
        print("lock still held:", e)
    ok = (
        took is not None
        and res.get("no_token") == 401
        and res.get("bad_token") == 401
        and res.get("token") == 200
        and code == 0
        and lock_free
    )
    if not ok:
        print("stderr tail:", err_path.read_text(errors="replace")[-3000:])
        if (tmp / "diag.log").exists():
            print("diag:", (tmp / "diag.log").read_text(errors="replace")[-6000:])
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
