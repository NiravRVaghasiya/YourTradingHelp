"""The engine against a fake Alpaca PAPER server: accept, reject, 422 duplicate, timeout then retry,
partial fill, cancel, market closed, broker-error counting, crash between send and status."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.fake_alpaca import FakeAlpaca
from tests.paper_helpers import PID, after, make_engine, make_world, put_plan, sessions
from yourtradinghelp.paper.alpaca_paper import AlpacaPaperBroker
from yourtradinghelp.paper.factory import make_broker
from yourtradinghelp.paper.types import OrderRequest

KEY, SECRET = "PKTEST000000000000", "fake-secret"
W = {"SPY": 0.2, "AAPL": 0.1}


@pytest.fixture()
def world(tmp_path: Path):  # type: ignore[no-untyped-def]
    st, cfg, profiles, inst, data_dir = make_world(tmp_path)
    cfg = cfg.model_copy(update={"paper": cfg.paper.model_copy(update={"broker": "alpaca_paper"})})
    fake = FakeAlpaca()
    broker = AlpacaPaperBroker(KEY, SECRET, fake, sleep=lambda _s: None)
    eng = make_engine(st, cfg, profiles, inst, data_dir, broker=broker)
    c = sessions(st, 4)
    yield st, eng, fake, c, data_dir
    st.close()


def _go(st: Any, eng: Any, c: list[Any], plan: dict[str, float] = W) -> dict[str, Any]:
    sid = put_plan(st, c[0], plan)
    eng.start(after(c[0]))
    return eng.after_scan(PID, sid, after(c[0]))  # type: ignore[no-any-return]


def _status(st: Any) -> dict[str, str]:
    df = st.query_df("SELECT symbol, status FROM paper_orders")
    return dict(zip(df["symbol"], df["status"], strict=True))


def _errors(eng: Any) -> int:
    return int(eng.state.broker_errors())


def test_accepted_orders_fill_and_reconcile(world) -> None:  # type: ignore[no-untyped-def]
    st, eng, fake, c, _ = world
    assert _go(st, eng, c)["sent"] == 2
    assert set(fake.hosts) == {"paper-api.alpaca.markets"}
    assert _status(st) == {"SPY": "sent", "AAPL": "sent"}
    for coid in list(fake.orders):
        fake.fill(coid, px=100.0)
    assert eng.sync(after(c[1])) == []
    assert _status(st) == {"SPY": "filled", "AAPL": "filled"}
    assert eng.engine_positions() == {s: p.qty for s, p in eng.broker.positions().items()}
    assert _errors(eng) == 0


def test_one_rejected_order_is_not_a_broker_error(world) -> None:  # type: ignore[no-untyped-def]
    st, eng, fake, c, _ = world
    fake.reject_next(403, "insufficient buying power")  # answers the first POST
    out = _go(st, eng, c)
    assert sorted(_status(st).values()) == ["rejected", "sent"] and out["sent"] == 1
    assert _errors(eng) == 0 and not eng.state.is_tripped()
    assert "order_rejected" in [e["type"] for e in eng.state.events()]


def test_a_422_validation_error_is_a_rejection_not_a_broker_error(world) -> None:  # type: ignore[no-untyped-def]
    st, eng, fake, c, _ = world
    fake.reject_next(422, "qty must be a whole number")
    _go(st, eng, c)
    assert "rejected" in _status(st).values()
    assert _errors(eng) == 0


def test_timeout_after_the_server_applied_the_order_gets_422_and_counts_as_success(world) -> None:  # type: ignore[no-untyped-def]
    st, eng, fake, c, _ = world
    fake.fail_next("timeout_after", match=("POST", "/v2/orders"))  # applied, response lost
    out = _go(st, eng, c)
    assert out["sent"] == 2
    assert len(fake.orders) == 2  # the retry hit 422 and did not create a second order
    assert _status(st) == {"SPY": "sent", "AAPL": "sent"}
    assert _errors(eng) == 0
    posts = [x for x in fake.calls if x == ("POST", "/v2/orders")]
    assert len(posts) == 3  # SPY twice (timeout, then the 422), AAPL once


def test_timeout_before_the_server_sees_it_is_retried(world) -> None:  # type: ignore[no-untyped-def]
    st, eng, fake, c, _ = world
    fake.fail_next("timeout_before", match=("POST", "/v2/orders"))
    assert _go(st, eng, c)["sent"] == 2
    assert len(fake.orders) == 2 and _errors(eng) == 0


def test_partial_fill_updates_positions_and_keeps_the_order_open(world) -> None:  # type: ignore[no-untyped-def]
    st, eng, fake, c, _ = world
    _go(st, eng, c)
    coid = next(k for k, o in fake.orders.items() if o["symbol"] == "SPY")
    q = float(fake.orders[coid]["qty"])
    fake.fill(coid, q / 2, 100.0)
    assert eng.sync(after(c[1])) == []
    assert _status(st)["SPY"] == "sent"
    assert eng.engine_positions()["SPY"] == pytest.approx(q / 2)
    fake.fill(coid, None, 101.0)
    assert eng.sync(after(c[1])) == []
    assert _status(st)["SPY"] == "filled"
    assert eng.engine_positions()["SPY"] == pytest.approx(q)


def test_kill_cancels_open_orders_and_flattens(world) -> None:  # type: ignore[no-untyped-def]
    st, eng, fake, c, _ = world
    _go(st, eng, c)
    spy = next(k for k, o in fake.orders.items() if o["symbol"] == "SPY")
    fake.fill(spy, px=100.0)  # SPY filled, AAPL still open
    eng.sync(after(c[1]))
    res = eng.kill("kill test", manual=True)
    assert res["flattened"]
    assert all(o["status"] in ("filled", "canceled") for o in fake.orders.values())
    assert [o["status"] for o in fake.orders.values()].count("canceled") == 1
    assert fake.positions["SPY"]["qty"] == 0
    assert eng.engine_positions() == {}
    assert eng.state.is_tripped()


def test_market_closed_refusal_of_a_market_on_open_order_is_a_rejection(world) -> None:  # type: ignore[no-untyped-def]
    st, eng, fake, c, _ = world
    fake.market_open = True  # opg orders are refused after the opening auction
    _go(st, eng, c)
    assert set(_status(st).values()) == {"rejected"}
    assert fake.orders == {} and _errors(eng) == 0 and not eng.state.is_tripped()


def test_three_consecutive_broker_errors_trip_the_switch_and_the_count_survives_a_restart(
    world,
) -> None:  # type: ignore[no-untyped-def]
    st, eng, fake, c, data_dir = world
    sid = put_plan(st, c[0], W)
    eng.start(after(c[0]))
    fake.unreachable = True
    eng.state.set_errors(1)  # one failed operation so far
    eng2 = make_engine(st, eng.cfg, eng.profiles, {}, data_dir, broker=eng.broker)  # restart
    assert _errors(eng2) == 1  # stored in paper_state, not in memory
    eng2.running = True
    eng2._broker_error(RuntimeError("second"))
    assert _errors(eng2) == 2 and not eng2.state.is_tripped()
    eng2.after_scan(PID, sid, after(c[0]))  # every failing operation counts
    assert eng2.state.is_tripped() and "consecutive broker errors" in str(eng2.state.reason())
    assert any("cannot reach the broker" in m for m in eng2.msgs)  # type: ignore[attr-defined]


def test_a_successful_call_resets_the_error_count(world) -> None:  # type: ignore[no-untyped-def]
    st, eng, fake, c, _ = world
    sid = put_plan(st, c[0], W)
    eng.start(after(c[0]))
    fake.fail_next("http:503", 3, match=("GET", "/v2/account"))  # the whole retry budget
    eng.snapshot_equity(after(c[0]))  # the account call fails three times: one broker error
    assert _errors(eng) == 1
    assert sid
    eng.reconcile()  # any successful call resets the count
    assert _errors(eng) == 0


def test_crash_between_send_and_status_adopts_the_order_and_sends_nothing_twice(world) -> None:  # type: ignore[no-untyped-def]
    st, eng, fake, c, data_dir = world
    sid = put_plan(st, c[0], W)
    eng.start(after(c[0]))
    from yourtradinghelp.paper import orders as po

    # the engine wrote the rows and the broker accepted SPY, then the process died before `sent`
    eng.after_scan(PID, sid, after(c[0]))
    st.execute("UPDATE paper_orders SET status='pending'")
    n_post = len([x for x in fake.calls if x == ("POST", "/v2/orders")])
    eng2 = make_engine(st, eng.cfg, eng.profiles, {}, data_dir, broker=eng.broker)
    eng2.start(after(c[0]))
    assert set(_status(st).values()) == {"sent"}
    assert len([x for x in fake.calls if x == ("POST", "/v2/orders")]) == n_post
    assert len(fake.orders) == 2
    assert po.client_order_id(PID, sid, "SPY", "buy", "entry", 1) in fake.orders


def test_a_retry_with_different_parameters_is_an_order_conflict(world) -> None:  # type: ignore[no-untyped-def]
    st, eng, fake, c, _ = world
    sid = put_plan(st, c[0], W)
    eng.start(after(c[0]))
    from yourtradinghelp.paper import orders as po

    eng.after_scan(PID, sid, after(c[0]))
    coid = po.client_order_id(PID, sid, "AAPL", "buy", "entry", 0)
    held = fake.orders[coid]["qty"]
    st.execute("UPDATE paper_orders SET status='pending', qty=qty+5 WHERE symbol='AAPL'")
    eng.resend_pending(PID, sid, c[0])  # a retry under the same id with another quantity
    kinds = [e["type"] for e in eng.state.events()]
    assert "order_conflict" in kinds
    assert fake.orders[coid]["qty"] == held and len(fake.orders) == 2  # the existing order is kept


def test_no_keys_no_network_for_the_engine_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import socket
    import urllib.request

    st, cfg, profiles, inst, data_dir = make_world(tmp_path)
    cfg = cfg.model_copy(update={"paper": cfg.paper.model_copy(update={"broker": "alpaca_paper"})})
    calls: list[object] = []

    def boom(*a: object, **k: object) -> None:
        calls.append(a)
        raise AssertionError("network call attempted")

    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    assert make_broker(cfg, profiles, inst, data_dir, st, env={}) is None
    assert calls == []
    OrderRequest("x", "SPY", "buy", 1.0)  # constructing a request is not a call
    st.close()
