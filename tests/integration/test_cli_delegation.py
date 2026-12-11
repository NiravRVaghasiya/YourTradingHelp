"""`yth fetch|scan|backtest` while an engine holds the lock: sent through its API (spec 8.1)."""

from __future__ import annotations

import shutil
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn
from typer.testing import CliRunner

from yourtradinghelp.api.main import create_app
from yourtradinghelp.cli import app
from yourtradinghelp.core.config import resolve_data_dir

runner = CliRunner()
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def engine(tmp_path: Path) -> Iterator[Path]:
    shutil.copytree(ROOT / "config", tmp_path / "config")
    cfg = tmp_path / "config" / "yourtradinghelp.yaml"
    assert runner.invoke(app, ["init", "--config", str(cfg)]).exit_code == 0
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    api = create_app(resolve_data_dir(cfg), cfg, port=port)
    server = uvicorn.Server(uvicorn.Config(api, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    yield cfg
    server.should_exit = True
    t.join(timeout=30)


def test_data_commands_go_through_the_running_engine(engine: Path) -> None:
    c = str(engine)
    r = runner.invoke(app, ["fetch", "--symbols", "SPY", "--source", "synthetic", "--config", c])
    assert r.exit_code == 0, r.output
    assert (
        "sent to the running engine" in r.output and "SPY:" in r.output and "rows from" in r.output
    )

    r = runner.invoke(app, ["backtest", "SPY", "--strategies", "sma_cross@20_50", "--config", c])
    assert r.exit_code == 0, r.output
    assert "strategy vs buy-and-hold" in r.output and "run " in r.output

    r = runner.invoke(app, ["scan", "--profile", "swing_equity", "--symbols", "SPY", "--config", c])
    assert r.exit_code == 0, r.output
    assert "scan " in r.output and "SPY" in r.output

    r = runner.invoke(app, ["backtest", "NOPE", "--config", c])  # the engine's refusal is shown
    assert r.exit_code != 0 and "bars for NOPE" in (r.output + str(r.exception))
