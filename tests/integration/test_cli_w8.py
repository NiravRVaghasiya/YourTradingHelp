"""Week 8 exit criteria on synthetic data: `yth portfolio backtest --profile swing_equity` runs
walk-forward with every cap respected, `yth regime compare` reports a winner, and
`yth pairs screen` lists the screen statistics."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from yourtradinghelp.cli import app
from yourtradinghelp.data.store import Store

runner = CliRunner()


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("w8cli")
    shutil.copytree(Path(__file__).resolve().parents[2] / "config", root / "config")
    mp = pytest.MonkeyPatch()
    mp.delenv("YOURTRADINGHELP_DATA_DIR", raising=False)
    cfg = str(root / "config" / "yourtradinghelp.yaml")
    assert runner.invoke(app, ["init", "--config", cfg]).exit_code == 0
    r = runner.invoke(
        app, ["fetch", "--symbols", "SPY,AAPL,NVDA,MSFT", "--source", "synthetic", "--config", cfg]
    )
    assert r.exit_code == 0, r.output
    yield root
    mp.undo()


def test_portfolio_backtest_swing_equity_respects_every_cap(project: Path) -> None:
    cfg = str(project / "config" / "yourtradinghelp.yaml")
    r = runner.invoke(app, ["portfolio", "backtest", "--profile", "swing_equity", "--config", cfg])
    assert r.exit_code == 0, r.output
    assert "caps respected: yes (0 of" in r.output
    for word in ("full", "validation", "oos", "effective bets", "largest cluster"):
        assert word in r.output
    with Store.open(project / "data") as st:
        assert st.get_split("swing_equity", "*", "portfolio") is not None


def test_regime_compare_reports_a_winner(project: Path) -> None:
    cfg = str(project / "config" / "yourtradinghelp.yaml")
    r = runner.invoke(app, ["regime", "compare", "--profile", "swing_equity", "--config", cfg])
    assert r.exit_code == 0, r.output
    assert "winner: rules" in r.output or "winner: hmm" in r.output
    assert "validation slice only" in r.output and "SPY" in r.output


def test_pairs_screen_lists_every_candidate(project: Path) -> None:
    cfg = str(project / "config" / "yourtradinghelp.yaml")
    r = runner.invoke(app, ["pairs", "screen", "--profile", "swing_equity", "--config", cfg])
    assert r.exit_code == 0, r.output
    assert "does not allow shorts" in r.output
    assert "candidates pass" in r.output and "coint p" in r.output
    with Store.open(project / "data") as st:
        assert len(st.query_df("SELECT * FROM pairs")) == 6  # 4 symbols: 6 candidate pairs
