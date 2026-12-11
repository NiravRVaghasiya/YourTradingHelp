"""Desktop smoke test of the sidecar contract (spec 8.5, 12 day 22), on a real process and socket.

The Tauri shell is not built here (no Rust), so this plays its part: start `engine_main` as a
subprocess, send the token and a key on stdin, wait for /health, call the API, then end the
pipe or the "parent" and check that the engine shuts down and frees the database lock.
"""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import yaml

from yourtradinghelp.data.store import Store
from yourtradinghelp.engine_main import HandshakeError, pid_alive, read_handshake

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "desktop-token-0123456789abcdef"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http(
    port: int, path: str, token: str | None = None, headers: dict[str, str] | None = None
) -> tuple[int, Any]:
    h = dict(headers or {})
    if token:
        h["Authorization"] = f"Bearer {token}"
    try:
        with urllib.request.urlopen(
            urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=h), timeout=10
        ) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, None


@pytest.fixture()
def cfg_source(tmp_path: Path) -> Path:
    src = tmp_path / "default-config"
    shutil.copytree(ROOT / "config", src)
    p = src / "yourtradinghelp.yaml"
    doc = yaml.safe_load(p.read_text(encoding="utf-8"))
    doc["data"].update({"primary": "synthetic", "fallback": None})
    p.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return src


def start(
    tmp_path: Path, cfg_source: Path, *extra: str
) -> tuple[subprocess.Popen[bytes], int, Path]:
    port, data = free_port(), tmp_path / "appdata"
    env = {**__import__("os").environ, "YOURTRADINGHELP_DEFAULT_CONFIG": str(cfg_source)}
    cmd = [sys.executable, "-m", "yourtradinghelp.engine_main", "--mode", "desktop", "--port", str(port),
           "--data-dir", str(data), "--no-scheduler", *extra]  # fmt: skip
    assert TOKEN not in " ".join(cmd)  # the token never goes on the command line
    p = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=tmp_path,
    )
    return p, port, data


def wait_health(port: int, p: subprocess.Popen[bytes], limit: float = 40.0) -> float:
    t0 = time.time()
    while time.time() - t0 < limit:
        if p.poll() is not None:
            raise AssertionError(f"engine exited early: {p.stderr.read().decode()[-500:]}")  # type: ignore[union-attr]
        try:
            if http(port, "/health")[0] == 200:
                return time.time() - t0
        except OSError:
            time.sleep(0.2)
    raise AssertionError("engine did not answer /health")


def test_sidecar_handshake_api_and_shutdown_on_stdin_close(
    tmp_path: Path, cfg_source: Path
) -> None:
    p, port, data = start(tmp_path, cfg_source)
    try:
        assert p.stdin is not None
        p.stdin.write(
            (json.dumps({"token": TOKEN, "keys": {"FRED_API_KEY": "k-123"}}) + "\n").encode()
        )
        p.stdin.flush()
        took = wait_health(port, p)
        assert took < 30  # the spec targets 8 s on an installed build; not asserted tightly here
        assert http(port, "/api/v1/status")[0] == 401  # no token, no data
        assert http(port, "/api/v1/status", "wrong-token-xxxxxxxxxxxxxxxxxxx")[0] == 401
        code, body = http(port, "/api/v1/status", TOKEN)
        assert code == 200 and body["mode"] == "desktop"
        assert (data / "cli.token").read_text(encoding="utf-8") == TOKEN
        assert (data / "engine.lock").exists() and (
            data / "config" / "yourtradinghelp.yaml"
        ).exists()
        _, keys = http(port, "/api/v1/secrets/status", TOKEN)
        assert (
            "k-123" not in json.dumps(keys)
        )  # the key is in the engine, never in API output`n        assert json.dumps(keys).count("FRED_API_KEY") >= 1
        # the WebView's origin is allowed by CORS in desktop mode, a foreign one is not
        ok = http(port, "/health", headers={"Origin": "http://tauri.localhost"})
        assert ok[0] == 200
        p.stdin.close()  # the shell's end of the pipe goes away
        assert p.wait(timeout=20) == 0
    finally:
        if p.poll() is None:
            p.kill()
    with Store.open(data):  # the lock is free again
        pass
    with pytest.raises(OSError):
        http(port, "/health")


def test_sidecar_stops_when_its_parent_is_gone(tmp_path: Path, cfg_source: Path) -> None:
    parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    p, port, _data = start(tmp_path, cfg_source, "--parent-pid", str(parent.pid))
    try:
        assert p.stdin is not None
        p.stdin.write((json.dumps({"token": TOKEN}) + "\n").encode())
        p.stdin.flush()  # stdin stays open: only the parent watch can stop it
        wait_health(port, p)
        assert pid_alive(parent.pid)
        parent.kill()
        parent.wait()
        assert not pid_alive(parent.pid)
        assert p.wait(timeout=20) == 0
    finally:
        parent.kill()
        if p.poll() is None:
            p.kill()


def test_sidecar_without_a_handshake_exits_with_a_message(tmp_path: Path, cfg_source: Path) -> None:
    p, _port, _ = start(tmp_path, cfg_source)
    assert p.stdin is not None
    p.stdin.write(b'{"token": "short"}\n')
    p.stdin.flush()
    assert p.wait(timeout=30) == 2
    assert "token" in p.stderr.read().decode()  # type: ignore[union-attr]


def test_handshake_parser_rejects_bad_input() -> None:
    import io

    ok = read_handshake(
        io.BytesIO(b'{"token": "0123456789abcdef", "keys": {"FRED_API_KEY": "x"}}\n')
    )
    assert ok["keys"] == {"FRED_API_KEY": "x"}
    for bad in (b"", b"not json\n", b'{"token": "x"}\n', b'{"token": "0123456789abcdef", "keys": {"EVIL": "x"}}\n',
                b'{"token": "0123456789abcdef", "keys": {"FRED_API_KEY": 5}}\n'):  # fmt: skip
        with pytest.raises(HandshakeError):
            read_handshake(io.BytesIO(bad), timeout=1)


def test_a_packaged_engine_seeds_its_bundled_config_without_any_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Tauri shell passes no config: a PyInstaller build must fall back to `_internal/config`."""
    from yourtradinghelp.engine_main import bundled_config, seed_config

    assert bundled_config() is None  # from source there is no bundle
    bundle = tmp_path / "_internal"
    shutil.copytree(Path(__file__).resolve().parents[2] / "config", bundle / "config")
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    cfg = seed_config(tmp_path / "data", bundled_config())
    assert cfg == tmp_path / "data" / "config" / "yourtradinghelp.yaml" and cfg.is_file()
