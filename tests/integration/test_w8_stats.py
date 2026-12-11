"""Week 8 day 36: leaderboard statistics from stored runs, the grid sweep and the Auditor checks."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from yourtradinghelp.agents.audit import judge_checks, neighbour_ratio
from yourtradinghelp.backtest.leaderboard import compute_stat_checks
from yourtradinghelp.cli import app
from yourtradinghelp.core.config import StatsCfg, load_config
from yourtradinghelp.data.store import Store

runner = CliRunner()
KEYS = [
    "sma_cross@20_50", "sma_cross@10_30", "sma_cross@30_90", "macd_cross@12_26_9", "donchian@20",
    "donchian@55", "supertrend@10_3", "rsi_extreme@14_30_70", "bollinger_bounce@20_2",
    "zscore_revert@20", "roc@20", "atr_breakout@14_2",
]  # fmt: skip


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("w8")
    shutil.copytree(Path(__file__).resolve().parents[2] / "config", root / "config")
    mp = pytest.MonkeyPatch()
    mp.delenv("YOURTRADINGHELP_DATA_DIR", raising=False)
    cfg = str(root / "config" / "yourtradinghelp.yaml")
    assert runner.invoke(app, ["init", "--config", cfg]).exit_code == 0
    r = runner.invoke(app, ["fetch", "--symbols", "SPY", "--source", "synthetic", "--config", cfg])
    assert r.exit_code == 0, r.output
    r = runner.invoke(
        app, ["backtest", "SPY", "--strategies", ",".join(KEYS), "--profile", "swing_equity",
              "--config", cfg],
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    yield root
    mp.undo()


def test_stat_checks_for_every_oos_run_with_pbo_over_twelve_configurations(project: Path) -> None:
    cfg = load_config(project / "config" / "yourtradinghelp.yaml")
    with Store.open(project / "data") as st:
        checks = compute_stat_checks(
            st, "swing_equity", "SPY", 252, StatsCfg(bootstrap_n=300), persist=True
        )
        stored = st.query_df("SELECT * FROM stat_checks")
    assert len(checks) == len(KEYS) == len(stored)
    for c in checks.values():
        assert c["n_trials"] == len(KEYS)
        assert c["pbo"] is not None and 0.0 <= c["pbo"] <= 1.0
        assert c["dsr"] is not None and 0.0 <= c["dsr"] <= 1.0
        assert c["ci_low"] is not None and c["ci_low"] < c["ci_high"]
        assert c["badge"] in ("robust", "not robust", "insufficient evidence")
    # random walks: the robust badge goes to 5% of strategies or fewer (spec exit criterion)
    assert sum(c["badge"] == "robust" for c in checks.values()) / len(checks) <= 0.05
    assert cfg.backtest.stats.pbo_blocks == 16


def test_grid_sweep_writes_a_heatmap_that_the_auditor_reads(project: Path) -> None:
    cfg = str(project / "config" / "yourtradinghelp.yaml")
    r = runner.invoke(
        app, ["backtest", "SPY", "--strategy", "sma_cross@20_50", "--profile", "swing_equity",
              "--grid", "fast=10:30:10,slow=40:60:10", "--config", cfg],
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "smoothness" in r.output and "cells 9" in r.output
    with Store.open(project / "data") as st:
        rows = st.query_df("SELECT * FROM robustness_runs")
        assert len(rows) == 1
        ratio = neighbour_ratio(st, "sma_cross@20_50")
        checks = compute_stat_checks(st, "swing_equity", "SPY", 252, StatsCfg(bootstrap_n=100))
    assert ratio is None or isinstance(ratio, float)
    assert next(iter(checks.values()))["n_trials"] == len(KEYS) + 8  # the grid's other 8 cells
    bad = runner.invoke(
        app, ["backtest", "SPY", "--strategy", "sma_cross@20_50", "--grid", "nope=1:2:1,slow=1:2:1",
              "--config", cfg],
    )  # fmt: skip
    assert bad.exit_code != 0 and "no parameter" in bad.output


def test_auditor_fails_on_deflated_sharpe_pbo_and_parameter_stability() -> None:
    base = dict(
        oos_trades=60, oos_sharpe=1.5, line=0.5, trials=12, sharpe_2x=1.0, recent=1.0, full=1.2,
        regime_share=40.0,
    )  # fmt: skip
    checks, _, trust = judge_checks(**base, dsr=0.97, pbo=0.2, neighbour_ratio=0.8)  # type: ignore[arg-type]
    assert trust == "high" and checks["deflated_sharpe"] == checks["pbo"] == "pass"
    for k, v in (("dsr", 0.5), ("pbo", 0.7), ("neighbour_ratio", 0.3)):
        args = {"dsr": 0.97, "pbo": 0.2, "neighbour_ratio": 0.8, k: v}
        _, reasons, trust = judge_checks(**base, **args)  # type: ignore[arg-type]
        assert trust == "low" and reasons
    checks, _, _ = judge_checks(**base)  # type: ignore[arg-type]
    assert checks["pbo"] == "not computed"
