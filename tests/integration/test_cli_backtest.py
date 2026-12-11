"""Week 1 exit criterion: `yth backtest SPY --strategies sma_cross@20_50` against buy-and-hold."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from yourtradinghelp.cli import app
from yourtradinghelp.data.store import Store

runner = CliRunner()


@pytest.fixture
def project(tmp_path: Path, project_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    shutil.copytree(project_root / "config", tmp_path / "config")
    monkeypatch.delenv("YOURTRADINGHELP_DATA_DIR", raising=False)
    cfg = str(tmp_path / "config" / "yourtradinghelp.yaml")
    assert runner.invoke(app, ["init", "--config", cfg]).exit_code == 0
    r = runner.invoke(app, ["fetch", "--symbols", "SPY", "--source", "synthetic", "--config", cfg])
    assert r.exit_code == 0, r.output
    return tmp_path


def test_backtest_prints_metrics_against_buy_and_hold(project: Path) -> None:
    cfg = str(project / "config" / "yourtradinghelp.yaml")
    r = runner.invoke(app, ["backtest", "SPY", "--strategies", "sma_cross@20_50", "--config", cfg])
    assert r.exit_code == 0, r.output
    for needle in (
        "sma_cross@20_50",
        "buy&hold",
        "Sharpe",
        "Max drawdown",
        "CAGR",
        "Excess CAGR",
        "slice=full",
    ):
        assert needle in r.output, needle


def test_backtest_persists_rows_and_split_is_stable(project: Path) -> None:
    cfg = str(project / "config" / "yourtradinghelp.yaml")
    args = [
        "backtest",
        "SPY",
        "--strategies",
        "sma_cross@20_50,macd_cross,donchian@20",
        "--config",
        cfg,
    ]
    assert runner.invoke(app, args).exit_code == 0
    with Store.open(project / "data") as st:
        runs = st.query_df("SELECT * FROM backtest_runs ORDER BY strategy_key")
        assert sorted(set(runs["strategy_key"])) == [
            "donchian@20",
            "macd_cross@12_26_9",
            "sma_cross@20_50",
        ]
        assert len(runs) == 9  # full + validation + oos for each strategy
        assert set(runs["slice"]) == {"full", "validation", "oos"}
        assert runs["config_hash"].str.len().eq(16).all() and runs["split_date"].notna().all()
        rid = runs.loc[
            (runs["strategy_key"] == "sma_cross@20_50") & (runs["slice"] == "full"), "run_id"
        ].iloc[0]
        n_eq = st.query_one("SELECT count(*) FROM equity_curves WHERE run_id=?", [rid])
        assert n_eq is not None and n_eq[0] > 1000
        metrics = json.loads(runs.loc[runs["run_id"] == rid, "metrics"].iloc[0])
        assert {"sharpe", "cagr", "excess_cagr"} <= metrics.keys()
        splits = st.query_df("SELECT * FROM backtest_splits")
        assert (
            len(splits) == 1 and splits["family"].iloc[0] == "trend"
        )  # one row per (profile, symbol, family)
        split0 = pd.Timestamp(splits["split_date"].iloc[0]).date()
    # rerun: same deterministic run ids, no duplicate rows, the split never moves
    assert runner.invoke(app, args).exit_code == 0
    with Store.open(project / "data") as st:
        assert len(st.query_df("SELECT run_id FROM backtest_runs")) == 9
        assert st.get_split("swing_equity", "SPY", "trend") == split0


def test_backtest_window_and_errors(project: Path) -> None:
    cfg = str(project / "config" / "yourtradinghelp.yaml")
    r = runner.invoke(
        app, ["backtest", "SPY", "--start", "2018-01-01", "--end", "2020-12-31", "--config", cfg]
    )
    assert r.exit_code == 0 and "2018-01-02..2020-12-31" in r.output
    assert (
        runner.invoke(app, ["backtest", "QQQ", "--config", cfg]).exit_code == 1
    )  # no bars fetched
    assert (
        runner.invoke(app, ["backtest", "SPY", "--strategies", "nope@1", "--config", cfg]).exit_code
        == 2
    )
    assert (
        runner.invoke(app, ["backtest", "SPY", "--profile", "ghost", "--config", cfg]).exit_code
        == 2
    )


def test_listing_commands() -> None:
    s = runner.invoke(app, ["strategies", "list"])
    assert s.exit_code == 0 and "sma_cross" in s.output and "donchian" in s.output
    i = runner.invoke(app, ["indicators", "list", "--pack", "core"])
    assert (
        i.exit_code == 0 and "supertrend" in i.output and len(i.output.strip().splitlines()) >= 20
    )


def test_oos_is_marked_consumed_after_a_config_change(project: Path) -> None:
    cfg_path = project / "config" / "yourtradinghelp.yaml"
    args = ["backtest", "SPY", "--strategies", "sma_cross@20_50", "--config", str(cfg_path)]
    first = runner.invoke(app, args)
    assert first.exit_code == 0 and "OOS consumed" not in first.output
    assert "slice=oos" in first.output and "slice=validation" in first.output
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8").replace("fee_bps: 10", "fee_bps: 11"), encoding="utf-8"
    )
    second = runner.invoke(app, args)
    assert second.exit_code == 0 and "slice=oos (OOS consumed)" in second.output
