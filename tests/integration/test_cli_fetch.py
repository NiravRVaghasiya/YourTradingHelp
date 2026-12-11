from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from yourtradinghelp.cli import app
from yourtradinghelp.data.lock import EngineBusy
from yourtradinghelp.data.store import Store

runner = CliRunner()


@pytest.fixture
def project(tmp_path: Path, project_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    shutil.copytree(project_root / "config", tmp_path / "config")
    monkeypatch.delenv("YOURTRADINGHELP_DATA_DIR", raising=False)
    return tmp_path


def test_init_and_fetch_synthetic_offline(project: Path) -> None:
    cfg = str(project / "config" / "yourtradinghelp.yaml")
    r = runner.invoke(app, ["init", "--config", cfg])
    assert r.exit_code == 0, r.output
    assert (project / "data" / "yourtradinghelp.duckdb").exists()
    r = runner.invoke(
        app, ["fetch", "--symbols", "SPY,BTC-USD", "--source", "synthetic", "--config", cfg]
    )
    assert r.exit_code == 0, r.output
    assert "SPY:" in r.output and "BTC-USD:" in r.output
    with Store.open(project / "data") as st:
        spy = st.read_bars("SPY", "1d")
        btc = st.read_bars("BTC-USD", "1d")
        assert len(spy) > 2000 and len(btc) > 3000  # ~10y; crypto trades 7 days a week
        # the last bar is the last *closed* session, never the in-progress one
        assert spy["close_ts"].max() <= st.read_bars("SPY", "1d")["fetched_at"].max()
    # re-running is incremental and idempotent
    r = runner.invoke(app, ["fetch", "--symbols", "SPY", "--source", "synthetic", "--config", cfg])
    assert r.exit_code == 0
    with Store.open(project / "data") as st:
        n = st.query_one("SELECT count(*) FROM bars WHERE symbol='SPY'")
        assert n is not None and n[0] == len(spy)


def test_fetch_fails_naming_pid_when_engine_holds_lock(project: Path) -> None:
    cfg = str(project / "config" / "yourtradinghelp.yaml")
    with Store.open(project / "data"):
        r = runner.invoke(
            app, ["fetch", "--symbols", "SPY", "--source", "synthetic", "--config", cfg]
        )
        assert r.exit_code == 3
        assert "pid" in r.output
        with pytest.raises(EngineBusy):
            Store.open(project / "data")


def test_bad_config_is_reported(project: Path) -> None:
    (project / "config" / "yourtradinghelp.yaml").write_text("watchlist: []\n", encoding="utf-8")
    r = runner.invoke(app, ["init", "--config", str(project / "config" / "yourtradinghelp.yaml")])
    assert r.exit_code == 2
