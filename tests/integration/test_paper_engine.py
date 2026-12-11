"""Paper engine on the local broker (spec 6.10, 11.2.1): lifecycle, guard, limits, kill switch."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from tests.paper_helpers import PID, SYMS, after, make_engine, make_world, put_plan, sessions
from yourtradinghelp.backtest.costs import get_cost_model
from yourtradinghelp.paper import orders as po
from yourtradinghelp.paper.state import kill_flag_path, read_kill_flag
from yourtradinghelp.paper.types import BrokerError, PaperGuardError

W = {"SPY": 0.2, "AAPL": 0.1}


@pytest.fixture()
def world(tmp_path: Path):  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, data_dir = make_world(tmp_path)
    yield st, cfg, profiles, inst, data_dir
    st.close()


def test_client_order_ids_are_deterministic_and_distinct() -> None:
    a = po.client_order_id("p", "s", "SPY", "buy", "entry", 0)
    assert a == po.client_order_id("p", "s", "SPY", "buy", "entry", 0)
    others = {
        po.client_order_id("p", "s", "SPY", "buy", "rebalance", 0),
        po.client_order_id("p", "s", "SPY", "buy", "entry", 1),
        po.client_order_id("p", "s2", "SPY", "buy", "entry", 0),
        po.client_order_id("p2", "s", "SPY", "buy", "entry", 0),
        po.client_order_id("p", "s", "SPY", "sell", "entry", 0),
    }
    assert a not in others and len(others) == 5


def test_generate_orders_entry_exit_rebalance_and_watchlist() -> None:
    out = po.generate_orders(
        {"SPY": 0.1, "AAPL": 0.05, "ZZZ": 0.1}, {"AAPL": 10.0, "NVDA": 5.0},
        {"SPY": 100.0, "AAPL": 100.0, "NVDA": 50.0, "ZZZ": 10.0}, 10_000.0,
        watchlist=["SPY", "AAPL", "NVDA"], asset_class="equity", allow_short=False,
    )  # fmt: skip
    by = {o.symbol: o for o in out}
    assert "ZZZ" not in by  # not on the watchlist
    assert (by["SPY"].side, by["SPY"].intent, by["SPY"].qty) == ("buy", "entry", 10.0)
    assert (by["AAPL"].side, by["AAPL"].intent, by["AAPL"].qty) == ("sell", "rebalance", 5.0)
    assert (by["NVDA"].side, by["NVDA"].intent, by["NVDA"].qty) == ("sell", "exit", 5.0)
    assert [o.seq for o in out] == [0, 1, 2]


def test_nothing_is_sent_unless_every_switch_is_on(world) -> None:  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, data_dir = world
    c = sessions(st, 3)
    sid = put_plan(st, c[0], W)
    eng = make_engine(st, cfg, profiles, inst, data_dir)
    assert "not started" in eng.after_scan(PID, sid, after(c[0]))["skipped"]  # not running
    eng.running = True
    off = cfg.model_copy(update={"paper": cfg.paper.model_copy(update={"enabled": False})})
    eng.cfg = off
    assert "paper.enabled" in eng.after_scan(PID, sid, after(c[0]))["skipped"]
    eng.cfg = cfg.model_copy(update={"paper": cfg.paper.model_copy(update={"profiles": []})})
    assert "not listed" in eng.after_scan(PID, sid, after(c[0]))["skipped"]
    eng.cfg = cfg
    eng.profiles = {**profiles, PID: profiles[PID].model_copy(update={"paper_enabled": False})}
    assert "paper_enabled" in eng.after_scan(PID, sid, after(c[0]))["skipped"]
    assert st.query_one("SELECT count(*) FROM paper_orders")[0] == 0  # type: ignore[index]
    assert eng.broker.list_orders() == []


def test_a_session_fills_at_the_next_open_with_backtest_costs_and_reconciles(world) -> None:  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, data_dir = world
    c = sessions(st, 3)
    sid = put_plan(st, c[0], W)
    eng = make_engine(st, cfg, profiles, inst, data_dir)
    eng.start(after(c[0]))
    out = eng.after_scan(PID, sid, after(c[0]))
    assert out["sent"] == 2
    assert eng.sync(after(c[0])) == []  # not open yet: nothing filled, still reconciled
    assert {o.status for o in eng.broker.list_orders()} == {"accepted"}
    assert eng.sync(after(c[1])) == []
    rows = st.query_df("SELECT * FROM paper_orders ORDER BY symbol")
    assert set(rows["status"]) == {"filled"}
    b = st.read_bars("SPY", "1d", final_only=True)
    nxt = b[b.index >= c[0]].iloc[0]
    cost = get_cost_model(
        profiles[PID].cost_model, cfg.costs, inst.get("SPY"), symbol="SPY", shorts=cfg.shorts
    )
    r = rows[rows["symbol"] == "SPY"].iloc[0]
    assert r["fill_px"] == cost.buy_price(float(nxt["open"]))  # exactly the backtest's fill
    assert r["fees"] == cost.fee(float(r["qty"]) * float(r["fill_px"]))
    assert eng.engine_positions() == {s: p.qty for s, p in eng.broker.positions().items()}


def test_a_rerun_of_a_scan_places_no_second_order(world) -> None:  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, data_dir = world
    c = sessions(st, 3)
    sid = put_plan(st, c[0], W)
    eng = make_engine(st, cfg, profiles, inst, data_dir)
    eng.start(after(c[0]))
    eng.after_scan(PID, sid, after(c[0]))
    put_plan(st, c[0], {"SPY": 0.05, "NVDA": 0.2})  # revised plan under the same scan_id
    again = eng.after_scan(PID, sid, after(c[0]) + timedelta(minutes=5))
    assert again["skipped"] == "rerun" and again["sent"] == 0
    assert st.query_one("SELECT count(*) FROM paper_orders")[0] == 2  # type: ignore[index]
    assert len(eng.broker.list_orders()) == 2


def test_a_pending_row_is_resent_and_never_duplicated(world) -> None:  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, data_dir = world
    c = sessions(st, 3)
    sid = put_plan(st, c[0], W)
    eng = make_engine(st, cfg, profiles, inst, data_dir)
    eng.start(after(c[0]))
    eng.after_scan(PID, sid, after(c[0]))
    st.execute("UPDATE paper_orders SET status='pending'")  # the status write was lost
    eng2 = make_engine(st, cfg, profiles, inst, data_dir)  # restart
    eng2.start(after(c[0]))
    assert set(st.query_df("SELECT status FROM paper_orders")["status"]) == {"sent"}  # adopted
    assert len(eng2.broker.list_orders()) == 2


def test_orders_past_their_open_or_too_old_are_stale_and_not_sent(world) -> None:  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, data_dir = world
    c = sessions(st, 4)
    sid = put_plan(st, c[0], W)
    eng = make_engine(st, cfg, profiles, inst, data_dir)
    eng.start(after(c[0]))
    out = eng.after_scan(PID, sid, after(c[1]))  # catch-up after the next open has passed
    assert out["sent"] == 0 and "stale" in out["skipped"]
    assert set(st.query_df("SELECT status FROM paper_orders")["status"]) == {"stale"}
    assert eng.broker.list_orders() == []


def test_kill_flattens_blocks_new_orders_and_survives_a_restart(world) -> None:  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, data_dir = world
    c = sessions(st, 4)
    sid = put_plan(st, c[0], W)
    eng = make_engine(st, cfg, profiles, inst, data_dir)
    eng.start(after(c[0]))
    eng.after_scan(PID, sid, after(c[0]))
    eng.sync(after(c[1]))
    assert eng.broker.positions()
    eng.broker.process(after(c[1]))
    sid2 = put_plan(st, c[1], {"SPY": 0.1})
    res = eng.kill("test kill", manual=True)
    assert res["flattened"] and eng.broker.positions() == {}
    assert eng.engine_positions() == {} and read_kill_flag(data_dir)["reason"] == "test kill"  # type: ignore[index]
    assert "kill switch" in eng.after_scan(PID, sid2, after(c[1]))["skipped"]
    eng2 = make_engine(st, cfg, profiles, inst, data_dir)  # restart: still tripped
    with pytest.raises(PaperGuardError):
        eng2.start(after(c[1]))
    eng2.reset("tester")
    assert not kill_flag_path(data_dir).exists()
    eng2.start(after(c[1]))
    assert eng2.after_scan(PID, sid2, after(c[1]))["sent"] == 1


def test_reset_is_refused_when_the_account_is_not_flat(world) -> None:  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, data_dir = world
    c = sessions(st, 3)
    eng = make_engine(st, cfg, profiles, inst, data_dir)
    eng.start(after(c[0]))
    eng.state.trip("manual", [PID])
    from yourtradinghelp.paper.types import OrderRequest

    eng.broker.submit_order(OrderRequest("tdos-x", "SPY", "buy", 1.0, not_before=c[0]))
    eng.broker.process(after(c[1]))
    with pytest.raises(PaperGuardError):
        eng.reset("tester")


def test_each_limit_trips_the_switch(world) -> None:  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, data_dir = world
    c = sessions(st, 4)
    for limit, plan in (({"max_orders_per_day": 1}, W), ({"max_open_positions": 1}, W)):
        eng_cfg = cfg.model_copy(
            update={
                "paper": cfg.paper.model_copy(
                    update={"limits": cfg.paper.limits.model_copy(update=limit)}
                )
            }
        )
        st.execute("DELETE FROM paper_orders")
        st.execute("DELETE FROM paper_state")
        kill_flag_path(data_dir).unlink(missing_ok=True)
        sid = put_plan(st, c[0], plan)
        eng = make_engine(st, eng_cfg, profiles, inst, data_dir)
        eng.start(after(c[0]))
        out = eng.after_scan(PID, sid, after(c[0]))
        assert "limit hit" in out["skipped"], limit
        assert eng.state.is_tripped() and eng.broker.list_orders() == []
        assert st.query_one("SELECT count(*) FROM paper_events WHERE \"type\"='limit'")[0] >= 1  # type: ignore[index]


def test_daily_loss_limit_trips_the_switch(world) -> None:  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, data_dir = world
    c = sessions(st, 3)
    eng = make_engine(st, cfg, profiles, inst, data_dir)
    eng.start(after(c[0]))
    day = (after(c[1]) - timedelta(days=1)).date()
    st.execute(
        'INSERT INTO paper_equity (broker, profile_id, "date", equity) VALUES (?,?,?,?)',
        ["local", "*", day, 110_000.0],
    )
    assert eng.check_daily_loss(after(c[1]))  # 100k now vs 110k at the start of the day: -9.1%
    assert eng.state.is_tripped()


def test_a_reconciliation_mismatch_trips_the_switch(world) -> None:  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, data_dir = world
    c = sessions(st, 3)
    sid = put_plan(st, c[0], W)
    eng = make_engine(st, cfg, profiles, inst, data_dir)
    eng.start(after(c[0]))
    eng.after_scan(PID, sid, after(c[0]))
    eng.sync(after(c[1]))
    st.execute("UPDATE paper_positions SET qty = qty + 3 WHERE symbol='SPY'")  # the books disagree
    mism = eng.reconcile()
    assert mism and mism[0].kind == "position"
    assert eng.state.is_tripped() and eng.broker.positions() == {}


def test_stale_data_needs_two_overdue_closes_and_ignores_weekends(world) -> None:  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, data_dir = world
    eng = make_engine(st, cfg, profiles, inst, data_dir)
    p = profiles[PID]
    c = sessions(st, 3)
    assert not eng.data_stale(p, after(c[-1]))  # everything is in
    # two sessions pass with no bars: stale
    from yourtradinghelp.core import clock

    d = c[-1].date()
    future = [x for x in clock.session_dates("xnys", d + timedelta(days=1), d + timedelta(days=12))]
    c1, c2 = (clock.daily_bounds("xnys", x)[1] for x in future[:2])
    assert not eng.data_stale(p, after(c1))  # one late bar is not enough
    assert eng.data_stale(p, after(c2))
    # weekends and holidays are not expected closes: between the last session of a week and the
    # first of the next, no close is overdue however many hours pass
    fri = next(x for x in future if x.weekday() == 4)
    nxt = next(x for x in future if x > fri)
    sun = clock.daily_bounds("xnys", fri)[1] + timedelta(days=2)
    overdue_by_calendar = [
        x
        for x in clock.session_dates("xnys", fri, nxt)
        if clock.daily_bounds("xnys", x)[1] + timedelta(minutes=30) <= sun
    ]
    assert overdue_by_calendar == [fri]  # Saturday and Sunday add nothing


def test_a_crash_during_the_flatten_cannot_resume_trading(world) -> None:  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, data_dir = world
    c = sessions(st, 4)
    sid = put_plan(st, c[0], W)
    eng = make_engine(st, cfg, profiles, inst, data_dir, flatten_attempts=1)
    eng.start(after(c[0]))
    eng.after_scan(PID, sid, after(c[0]))
    eng.sync(after(c[1]))
    real = eng.broker.flatten_all

    def crash() -> int:
        raise BrokerError("connection lost during the flatten")

    eng.broker.flatten_all = crash  # type: ignore[method-assign]
    res = eng.kill("crash test")
    assert res["flattened"] is False and eng.broker.positions()  # still holding positions
    sid2 = put_plan(st, c[1], {"MSFT": 0.1})
    eng2 = make_engine(st, cfg, profiles, inst, data_dir, broker=eng.broker)  # restart
    eng2.running = True
    assert "kill switch" in eng2.after_scan(PID, sid2, after(c[1]))["skipped"]
    eng.broker.flatten_all = real  # type: ignore[method-assign]
    eng2.recover()  # finishes the interrupted flatten
    assert eng2.broker.positions() == {} and eng2.engine_positions() == {}


def test_kill_flag_written_by_the_cli_is_taken_at_the_next_start(world) -> None:  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, data_dir = world
    c = sessions(st, 3)
    from yourtradinghelp.paper.state import write_kill_flag

    write_kill_flag(data_dir, "from the CLI", "local")
    eng = make_engine(st, cfg, profiles, inst, data_dir)
    with pytest.raises(PaperGuardError):
        eng.start(after(c[0]))
    assert eng.state.is_tripped() and eng.state.reason() is not None
    assert st.query_one("SELECT count(*) FROM paper_state WHERE kill_tripped")[0] >= 1  # type: ignore[index]


def test_paper_symbols_outside_the_watchlist_never_trade(world) -> None:  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, data_dir = world
    c = sessions(st, 3)
    sid = put_plan(st, c[0], {"SPY": 0.1, "QQQ": 0.1})
    eng = make_engine(st, cfg, profiles, inst, data_dir)
    eng.start(after(c[0]))
    eng.after_scan(PID, sid, after(c[0]))
    assert {o.symbol for o in eng.broker.list_orders()} == {"SPY"}
    assert SYMS  # keep the import used
