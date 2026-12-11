"""Start-up time guard: loading the engine and every strategy must not pull
in scipy or LightGBM; `preload_native` does that later, before the stdin watcher starts."""

from __future__ import annotations

import subprocess
import sys

from yourtradinghelp.engine_main import NATIVE_PRELOAD, preload_native


def test_discover_does_not_import_heavy_native_modules() -> None:
    code = (
        "import sys\n"
        "import yourtradinghelp.engine_main\n"
        "from yourtradinghelp.strategies.registry import discover\n"
        "discover()\n"
        "bad = [m for m in ('scipy', 'lightgbm') if m in sys.modules]\n"
        "print(','.join(bad))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == ""


def test_preload_native_loads_every_listed_module() -> None:
    assert preload_native() == []
    for name in NATIVE_PRELOAD:
        assert name in sys.modules


def test_stdin_watcher_starts_after_the_preload() -> None:
    """The Week 6 deadlock guard: in `run`, `preload_native()` is called before `watch_orphan`."""
    import inspect

    from yourtradinghelp import engine_main

    src = inspect.getsource(engine_main.run)
    assert src.index("preload_native()") < src.index("watch_orphan(")
