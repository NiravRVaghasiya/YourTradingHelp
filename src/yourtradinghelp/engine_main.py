"""Entry point of the desktop sidecar and the hosted container (spec 8.5, A8.4).

    yourtradinghelp-engine --mode desktop --port P --data-dir DIR [--parent-pid PID] [--config FILE]
    yourtradinghelp-engine --mode hosted  --port 8000 --data-dir /data --host 0.0.0.0

Desktop: the shell sends one JSON line on stdin, `{"token": "...", "keys": {"NAME": "value"}}`,
so neither the token nor a key ever appears on the command line, where other local processes can
read it. The engine puts the keys in its own environment, takes `engine.lock` (through the store)
and writes `cli.token`. It then watches its parent process and the stdin pipe: when either is
gone it shuts down cleanly (scheduler stopped, jobs drained, DuckDB closed), so a crashed shell
never leaves an engine holding the database lock and the port.

Hosted: no stdin handshake. The password comes from `yth set-password`, the keys from the
server environment, and the engine refuses to start without a password and an https domain.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

from yourtradinghelp.api.auth import MIN_PASSWORD  # noqa: F401  (re-exported for the setup scripts)
from yourtradinghelp.secrets_store import SECRET_NAME_OK

HANDSHAKE_TIMEOUT_S = 15.0
POLL_S = 1.0
SHUTDOWN_GRACE_S = 5  # under the Tauri shell's 15 s kill deadline (src-tauri/src/main.rs)


class HandshakeError(RuntimeError):
    pass


def read_handshake(stream: IO[bytes], timeout: float = HANDSHAKE_TIMEOUT_S) -> dict[str, Any]:
    """One JSON line from the shell: `token` (required) and `keys` (optional mapping)."""
    box: list[bytes] = []
    t = threading.Thread(target=lambda: box.append(stream.readline()), daemon=True)
    t.start()
    t.join(timeout)
    if not box or not box[0].strip():
        raise HandshakeError("no handshake line on stdin (the shell must send the token first)")
    try:
        doc = json.loads(box[0])
    except json.JSONDecodeError as e:
        raise HandshakeError("the handshake line is not JSON") from e
    token = doc.get("token") if isinstance(doc, dict) else None
    if not isinstance(token, str) or len(token) < 16:
        raise HandshakeError("the handshake needs a token of at least 16 characters")
    keys = doc.get("keys") or {}
    if not isinstance(keys, dict) or not all(
        SECRET_NAME_OK(str(k)) and isinstance(v, str) for k, v in keys.items()
    ):
        raise HandshakeError("the handshake keys must map known secret names to strings")
    return {"token": token, "keys": dict(keys)}


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(k32.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def watch_orphan(
    on_orphan: Callable[[str], None],
    *,
    parent_pid: int | None,
    stdin: IO[bytes] | None,
    poll: float = POLL_S,
) -> list[threading.Thread]:
    """Call `on_orphan(reason)` once when the parent process is gone or stdin reaches EOF."""
    fired = threading.Event()

    def fire(reason: str) -> None:
        if not fired.is_set():
            fired.set()
            on_orphan(reason)

    def poll_parent() -> None:
        while not fired.is_set():
            if parent_pid is not None and not pid_alive(parent_pid):
                fire("parent process exited")
                return
            time.sleep(poll)

    def wait_stdin() -> None:
        assert stdin is not None
        while stdin.read(
            4096
        ):  # the shell writes nothing more; EOF means its end of the pipe closed
            pass
        fire("stdin closed")

    threads = []
    if parent_pid is not None:
        threads.append(threading.Thread(target=poll_parent, daemon=True))
    if stdin is not None:
        threads.append(threading.Thread(target=wait_stdin, daemon=True))
    for t in threads:
        t.start()
    return threads


NATIVE_PRELOAD = ("scipy.linalg.blas", "scipy.special", "scipy.stats", "lightgbm")


def preload_native() -> list[str]:
    """Import the compiled modules strategies load lazily (scipy, LightGBM); returns the failures.

    On Windows a DLL load while another thread sits in a synchronous ReadFile on the stdin pipe
    deadlocks (Week 6). Calling this before `watch_orphan` starts its stdin reader keeps that
    order without making `/health` wait for the 2-3 s these imports take.
    """
    import importlib

    failed = []
    for name in NATIVE_PRELOAD:
        try:
            importlib.import_module(name)
        except Exception:  # noqa: BLE001  an optional module must not stop the engine
            failed.append(name)
    return failed


def bundled_config() -> Path | None:
    """The default config shipped inside a PyInstaller build (`_internal/config`); None from source."""
    base = getattr(sys, "_MEIPASS", None)
    return Path(base) / "config" if base else None


def seed_config(data_dir: Path, source: Path | None) -> Path:
    """`<data-dir>/config` is the writable config of a desktop install; seeded once from `source`
    (the bundled defaults) so Settings can save without touching the install folder."""
    cfg_dir = data_dir / "config"
    if not cfg_dir.exists():
        if source is None or not source.is_dir():
            raise HandshakeError(
                "no config folder: pass --config or set YOURTRADINGHELP_DEFAULT_CONFIG"
            )
        shutil.copytree(source, cfg_dir)
    return cfg_dir / "yourtradinghelp.yaml"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="yourtradinghelp-engine", description="YourTradingHelp engine sidecar"
    )
    ap.add_argument("--mode", choices=["desktop", "hosted", "local"], required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--config", type=Path, help="yourtradinghelp.yaml; default <data-dir>/config")
    ap.add_argument("--parent-pid", type=int, help="shut down when this process exits")
    ap.add_argument("--no-scheduler", action="store_true")
    ap.add_argument("--web-dir", type=Path, help="serve this built web app too (hosted, testing)")
    return ap


def run(argv: list[str], stdin: IO[bytes] | None = None) -> int:
    import uvicorn

    from yourtradinghelp.api.main import HostedStartError, create_app
    from yourtradinghelp.data.lock import EngineBusy
    from yourtradinghelp.strategies.registry import discover

    # Load every strategy module before any thread blocks reading stdin (Week 6 deadlock, see
    # `preload_native`). Strategy modules no longer import scipy or lightgbm at module level.
    discover()

    args = build_parser().parse_args(argv)
    stdin = stdin if stdin is not None else sys.stdin.buffer
    args.data_dir.mkdir(parents=True, exist_ok=True)
    token: str | None = None
    try:
        if args.mode == "desktop":
            hs = read_handshake(stdin)
            token = hs["token"]
            os.environ.update(hs["keys"])  # the OS keychain's keys, for this process only
        default_cfg = os.environ.get("YOURTRADINGHELP_DEFAULT_CONFIG")
        cfg_path = args.config or seed_config(  # the shell passes neither: use the bundled one
            args.data_dir, Path(default_cfg) if default_cfg else bundled_config()
        )
        app = create_app(
            args.data_dir, cfg_path, token=token, port=args.port, scheduler=not args.no_scheduler,
            mode=args.mode, web_dir=args.web_dir,
            allowed_hosts=[args.host] if args.host not in ("127.0.0.1", "localhost") else None,
        )  # fmt: skip
    except (HandshakeError, HostedStartError) as e:
        print(f"yourtradinghelp-engine: {e}", file=sys.stderr)
        return 2
    # timeout_graceful_shutdown: on Windows, CPython's proactor skips Server._detach when
    # sock.shutdown() raises ConnectionResetError on a client that already reset, so
    # Server.wait_closed() never returns and uvicorn's shutdown hangs (about 1 run in 8). With a
    # timeout uvicorn stops waiting and still runs the lifespan shutdown (store closed, lock freed).
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=args.host,
            port=args.port,
            log_level="warning",
            timeout_graceful_shutdown=SHUTDOWN_GRACE_S,
        )
    )
    if args.mode == "desktop":
        # The heavy native modules load in a thread while uvicorn starts, and the stdin watcher
        # starts only after they are loaded (see `preload_native`), so /health does not wait for
        # them and no DLL load ever overlaps a blocked stdin read.
        def start_watchers() -> None:
            preload_native()
            watch_orphan(
                lambda why: setattr(server, "should_exit", True),
                parent_pid=args.parent_pid,
                stdin=stdin,
            )

        threading.Thread(target=start_watchers, daemon=True).start()
    try:
        server.run()
    except EngineBusy as e:
        print(f"yourtradinghelp-engine: {e}", file=sys.stderr)
        return 3
    return 0


def main() -> None:
    code = run(sys.argv[1:])
    sys.stdout.flush()
    sys.stderr.flush()
    # A watcher thread may still be blocked reading stdin. On Windows, normal interpreter exit
    # then crashes (access violation, 0xC0000005, seen in the parent-exit smoke test), so leave
    # directly; the store and the scheduler were already closed by the app's lifespan.
    os._exit(code)


if __name__ == "__main__":
    main()
