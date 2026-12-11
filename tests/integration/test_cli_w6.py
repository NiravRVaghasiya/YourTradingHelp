"""Week 6 exit criterion: `yth backtest EURUSD --profile swing_fx` and
`yth backtest SPY --profile day_equity` run with the right costs and sessions."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from yourtradinghelp.cli import app
from yourtradinghelp.data.store import Store

runner = CliRunner()


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("w6")
    shutil.copytree(Path(__file__).resolve().parents[2] / "config", root / "config")
    mp = pytest.MonkeyPatch()
    mp.delenv("YOURTRADINGHELP_DATA_DIR", raising=False)
    cfg = str(root / "config" / "yourtradinghelp.yaml")
    assert runner.invoke(app, ["init", "--config", cfg]).exit_code == 0
    for sym, tf in (("EURUSD", "4h"), ("SPY", "5m")):
        r = runner.invoke(
            app,
            [
                "fetch",
                "--symbols",
                sym,
                "--source",
                "synthetic",
                "--timeframe",
                tf,
                "--config",
                cfg,
            ],
        )
        assert r.exit_code == 0, r.output
    yield root
    mp.undo()


def bt(project: Path, *args: str) -> str:
    cfg = str(project / "config" / "yourtradinghelp.yaml")
    r = runner.invoke(app, ["backtest", *args, "--config", cfg])
    assert r.exit_code == 0, r.output
    return r.output


def test_swing_fx_runs_with_fx_costs_and_the_fx_session(project: Path) -> None:
    out = bt(project, "EURUSD", "--profile", "swing_fx", "--strategies", "sma_cross@120_300")
    assert "profile=swing_fx" in out and "buy&hold" in out
    assert (
        "'model': 'fx'" in out and "'swap_long': -0.5" in out and "session=fx_24x5 bars=4h" in out
    )
    assert (
        "short side is not built" not in out
    )  # day 36: shorts exist (long/flat strategies stay so)
    assert "swap_short" in out
    with Store.open(project / "data") as st:
        rows = st.query_df("SELECT costs FROM backtest_runs WHERE profile_id='swing_fx'")
    assert "swap_long" in rows.iloc[0]["costs"]


def test_day_equity_runs_with_intraday_costs_sessions_and_flat_at_the_close(project: Path) -> None:
    out = bt(
        project,
        "SPY",
        "--profile",
        "day_equity",
        "--strategies",
        "orb@15,vwap_revert@2sd,intraday_momentum",
    )
    assert out.count("profile=day_equity") == 3
    assert "'model': 'equity_intraday'" in out and "'spread': 0.01" in out
    assert "session=XNYS bars=5m  eod_flat" in out
    assert "insufficient evidence" in out  # about 60 days of 5-minute bars
    with Store.open(project / "data") as st:
        trades = st.query_df(
            "SELECT t.exit_reason, t.exit_ts, t.entry_ts FROM backtest_trades t "
            "JOIN backtest_runs r USING (run_id) WHERE r.profile_id='day_equity'"
        )
    assert len(trades) > 0
    assert (trades["exit_reason"].isin(["eod", "stop", "target", "signal"])).all()
    same_day = trades["entry_ts"].dt.tz_localize("UTC").dt.tz_convert(
        "America/New_York"
    ).dt.date == (trades["exit_ts"].dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.date)
    assert same_day.all()  # no position is held across a session close
