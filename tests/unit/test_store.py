from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from tests.helpers import make_bars
from tradeos.core.schemas import Signal
from tradeos.data.lock import EngineBusy, is_locked, read_holder
from tradeos.data.store import TABLES, Store, apply_adjustment


@pytest.fixture
def store(tmp_path: Path):  # type: ignore[no-untyped-def]
    s = Store.open(tmp_path / "data")
    yield s
    s.close()


def test_all_section7_tables_exist(store: Store) -> None:
    assert set(TABLES) <= store.tables()
    assert len(TABLES) == 32


def test_bars_roundtrip_and_idempotent_upsert(store: Store) -> None:
    bars = make_bars(end=date(2020, 3, 31))
    assert store.upsert_bars(bars) == len(bars)
    assert store.upsert_bars(bars) == len(bars)  # same rows again: no duplicates
    n = store.query_one("SELECT count(*) FROM bars")
    assert n is not None and n[0] == len(bars)
    got = store.read_bars("SPY", "1d")
    assert len(got) == len(bars)
    assert str(got.index.tz) == "UTC" and str(got["close_ts"].dt.tz) == "UTC"
    assert (got["close_ts"] > got.index).all()
    assert got["is_final"].all()
    pd.testing.assert_series_equal(
        got["close"].reset_index(drop=True), bars["close"].reset_index(drop=True), check_names=False
    )


def test_upsert_updates_revised_values(store: Store) -> None:
    bars = make_bars(end=date(2020, 1, 31))
    store.upsert_bars(bars)
    rev = bars.copy()
    rev.loc[rev.index[-1], "close"] = rev.loc[rev.index[-1], "close"] * 1.0  # same
    rev.loc[rev.index[-1], "high"] = rev["high"].iloc[-1] + 1.0
    store.upsert_bars(rev)
    assert store.read_bars("SPY", "1d")["high"].iloc[-1] == pytest.approx(rev["high"].iloc[-1])


def test_naive_timestamps_rejected(store: Store) -> None:
    bars = make_bars(end=date(2020, 1, 31))
    bars["ts"] = bars["ts"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="naive"):
        store.upsert_bars(bars)


def test_visibility_rule_hides_incomplete_bar(store: Store) -> None:
    bars = make_bars(end=date(2020, 1, 31))
    store.upsert_bars(bars)
    t = 5
    close_t = bars["close_ts"].iloc[t].to_pydatetime()
    # decision_time = close_ts(t) + latency: step t sees bar t and nothing later
    seen = store.read_bars("SPY", "1d", decision_time=close_t + timedelta(seconds=5), latency_s=5)
    assert len(seen) == t + 1
    # 1 second before bar t closes (plus latency) it is not visible
    seen = store.read_bars("SPY", "1d", decision_time=close_t + timedelta(seconds=4), latency_s=5)
    assert len(seen) == t


def test_final_only_filters_unfinished_revisable_rows(store: Store) -> None:
    close = make_bars(end=date(2020, 1, 10))["close_ts"].iloc[-1].to_pydatetime()
    # fetched 10 minutes after the last close (< 30 min finality): that row is not final
    bars = make_bars(end=date(2020, 1, 10), fetched_at=close + timedelta(minutes=10))
    assert bars["is_final"].tolist() == [True] * (len(bars) - 1) + [False]
    store.upsert_bars(bars)
    finals = store.read_bars("SPY", "1d", final_only=True)
    assert len(finals) == len(bars) - 1


def test_source_never_spliced_and_canonical_view(store: Store) -> None:
    a = make_bars(end=date(2020, 6, 30), source="yahoo")
    b = make_bars(end=date(2020, 3, 31), source="stooq", seed=99)
    store.upsert_bars(a)
    store.upsert_bars(b)
    # whole window comes from the source with most rows
    got = store.read_bars("SPY", "1d", sources=["yahoo", "stooq"])
    assert set(got["source"]) == {"yahoo"}
    # tie goes to priority order
    c = make_bars(end=date(2020, 3, 31), source="yahoo")
    s2_dir = store.data_dir.parent / "d2"
    with Store.open(s2_dir) as s2:
        s2.upsert_bars(c)
        s2.upsert_bars(b)
        assert set(s2.read_bars("SPY", "1d", sources=["stooq", "yahoo"])["source"]) == {"stooq"}
        assert set(s2.read_bars("SPY", "1d", sources=["yahoo", "stooq"])["source"]) == {"yahoo"}
        # the canonical view keeps one row per (symbol, timeframe, ts), primary first
        s2.set_source_priority(["stooq", "yahoo"])
        v = s2.query_df("SELECT source FROM bars_canonical")
        assert set(v["source"]) == {"stooq"}
        assert len(v) == len(c)
    with pytest.raises(ValueError):
        store.set_source_priority(["x'; DROP TABLE bars; --"])


def test_adjustment_factor(store: Store) -> None:
    bars = make_bars(end=date(2020, 1, 31))
    bars["adj_close"] = bars["close"] * 0.5
    store.upsert_bars(bars)
    adj = store.read_bars("SPY", "1d", adjusted=True)
    assert (adj["close"] / bars["close"].to_numpy()).round(9).eq(0.5).all()
    assert (adj["high"] >= adj[["open", "close"]].max(axis=1) - 1e-9).all()
    raw = apply_adjustment(bars.assign(adj_close=float("nan")))
    assert (raw["adj_factor"] == 1.0).all()


def test_replace_series(store: Store) -> None:
    store.upsert_bars(make_bars(end=date(2020, 3, 31)))
    new = make_bars(end=date(2020, 2, 14))
    assert store.replace_series(new, "SPY", "1d", "synthetic") == len(new)
    assert len(store.read_bars("SPY", "1d")) == len(new)


def test_split_is_written_once_and_never_moves(store: Store) -> None:
    d1 = store.write_split_once("swing_equity", "SPY", "trend", date(2021, 1, 4), 0.6)
    d2 = store.write_split_once("swing_equity", "SPY", "trend", date(2022, 6, 1), 0.6)
    assert d1 == d2 == date(2021, 1, 4)
    assert store.get_split("swing_equity", "SPY", "meanrev") is None


def test_running_jobs_failed_on_restart(tmp_path: Path) -> None:
    s = Store.open(tmp_path)
    s.create_job("j1", "scan", {"a": 1})
    s.create_job("j2", "backtest", {})
    s.finish_job("j2", "done")
    s.close()
    s = Store.open(tmp_path)
    try:
        st = dict(s.query_df("SELECT job_id, status FROM jobs").itertuples(index=False))
        assert st == {"j1": "failed", "j2": "done"}
    finally:
        s.close()


def test_single_writer_lock(tmp_path: Path) -> None:
    s = Store.open(tmp_path)
    try:
        assert is_locked(tmp_path)
        holder = read_holder(tmp_path)
        assert holder is not None and holder["pid"] > 0
        with pytest.raises(EngineBusy, match="pid"):
            Store.open(tmp_path)
    finally:
        s.close()
    assert not is_locked(tmp_path)  # a stale lock file does not count
    Store.open(tmp_path).close()


def test_scan_row_reused_and_signals_upserted(store: Store) -> None:
    from tradeos.core.ids import scan_id

    close = datetime(2024, 1, 3, 21, 0, tzinfo=UTC)
    sid = scan_id("swing_equity", close)
    for status in ("running", "done"):
        store.upsert_scan(sid, "swing_equity", close, status=status)
    rows = store.query_df("SELECT * FROM scans")
    assert len(rows) == 1 and rows["status"].iloc[0] == "done"
    sig = Signal(
        symbol="SPY", ts=close, timeframe="1d", profile_id="swing_equity",
        strategy_key="sma_cross@20_50", family="trend", action="BUY", confidence=0.4,
        reason="r", evidence={"x": 1.0},
    )  # fmt: skip
    store.upsert_signals(sid, [sig])
    store.upsert_signals(sid, [sig.model_copy(update={"action": "SELL"})])
    out = store.query_df("SELECT action FROM signals")
    assert out["action"].tolist() == ["SELL"]
    with pytest.raises(duckdb.ConstraintException):
        store.execute("INSERT INTO scans (scan_id, profile_id, status) VALUES ('s', 'p', 'weird')")


def test_paper_order_client_id_unique(store: Store) -> None:
    ins = "INSERT INTO paper_orders (order_id, client_order_id, status) VALUES (?, ?, 'pending')"
    store.execute(ins, ["o1", "c1"])
    with pytest.raises(duckdb.ConstraintException):
        store.execute(ins, ["o2", "c1"])
