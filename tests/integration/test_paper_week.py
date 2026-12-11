"""Week 9 exit criterion: a paper session on the local broker runs a full simulated week of demo
data with zero reconciliation mismatches; the kill switch works from the engine and the CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.paper_helpers import PID, make_engine, make_world
from yourtradinghelp.paper import tracking
from yourtradinghelp.paper.simulate import simulate_week


@pytest.fixture(scope="module")
def week(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, data_dir = make_world(tmp_path_factory.mktemp("w9week"))
    eng = make_engine(st, cfg, profiles, inst, data_dir)
    rows = simulate_week(st, cfg, profiles[PID], eng, days=5)
    yield st, cfg, profiles, inst, data_dir, eng, rows
    st.close()


def test_a_simulated_week_has_zero_reconciliation_mismatches(week) -> None:  # type: ignore[no-untyped-def]
    st, _cfg, _p, _i, _d, eng, rows = week
    assert len(rows) == 5
    assert sum(r["mismatches"] for r in rows) == 0
    assert not eng.state.is_tripped()
    assert st.query_one("SELECT count(*) FROM paper_events WHERE \"type\"='mismatch'")[0] == 0  # type: ignore[index]
    assert eng.reconcile(trip=False) == []
    statuses = set(st.query_df("SELECT status FROM paper_orders")["status"])
    assert statuses <= {"filled", "sent", "stale", "cancelled"}, statuses


def test_every_scan_wrote_one_plan_and_scan_ids_are_deterministic(week) -> None:  # type: ignore[no-untyped-def]
    st, _cfg, _p, _i, _d, _eng, rows = week
    ids = [r["scan_id"] for r in rows]
    assert len(set(ids)) == 5
    n = st.query_one("SELECT count(*) FROM portfolio_plans WHERE profile_id=?", [PID])
    assert n is not None and n[0] >= 5


def test_the_week_is_idempotent_on_a_rerun(week) -> None:  # type: ignore[no-untyped-def]
    st, _cfg, _p, _i, _d, eng, rows = week
    before = st.query_one("SELECT count(*) FROM paper_orders")[0]  # type: ignore[index]
    for r in rows:
        again = eng.after_scan(PID, r["scan_id"])
        assert again.get("sent", 0) == 0
    assert st.query_one("SELECT count(*) FROM paper_orders")[0] == before  # type: ignore[index]


def test_tracking_report_and_shadow_book(week) -> None:  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, _d, eng, rows = week
    rep = tracking.report(st, cfg, profiles[PID], inst, "local")
    assert len(rep["paper"]) >= 5 and rep["backtest"]
    assert rep["tracking_error"] is None or rep["tracking_error"] >= 0
    if any(r["orders"] for r in rows):
        # fractional shadow vs whole-share paper: the gap is rounding and timing, below 1%
        assert abs(rep["final_gap"]) < 0.01


def test_kill_from_the_engine_flattens_the_demo_account(week) -> None:  # type: ignore[no-untyped-def]
    _st, _cfg, _p, _i, _d, eng, _rows = week
    res = eng.kill("end of week test", manual=True)
    assert res["flattened"] and eng.broker.positions() == {} and eng.state.is_tripped()


def test_decay_needs_two_checks_in_a_row(tmp_path: Path) -> None:
    st, cfg, profiles, inst, data_dir = make_world(tmp_path)
    eng = make_engine(st, cfg, profiles, inst, data_dir)
    rng = np.random.default_rng(0)
    bad = {"s1": rng.normal(-0.002, 0.01, 130)}
    assert (
        tracking.check_decay(st, eng.state, bad, {"s1": 0.5}) == []
    )  # first check: not flagged yet
    assert tracking.check_decay(st, eng.state, bad, {"s1": 0.5}) == ["s1"]  # second in a row
    short = {"s2": rng.normal(0, 0.01, 50)}
    assert tracking.check_decay(st, eng.state, short, {"s2": 0.5}) == []  # fewer than 126 bars
    assert tracking.rolling_sharpe(np.zeros(130)) is None
    st.close()


def test_tracking_error_zero_for_identical_series() -> None:
    s = pd.Series([100.0, 101, 103, 102, 105], index=pd.date_range("2026-01-01", periods=5))
    assert tracking.tracking_error(s, s)["tracking_error"] == 0.0
