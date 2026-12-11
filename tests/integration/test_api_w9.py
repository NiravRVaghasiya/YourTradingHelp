"""Week 9 routes: portfolio plan, portfolio backtest, robustness, regime compare, pair series, paper."""

from __future__ import annotations

import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from yourtradinghelp.api.main import create_app
from yourtradinghelp.cli import app as cli_app

TOKEN = "t-123"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ROOT = Path(__file__).resolve().parents[2]
V1 = "/api/v1"
PID = "swing_equity"


def _wait(c: TestClient, job_id: str, timeout: float = 300.0) -> dict[str, Any]:
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"{V1}/jobs/{job_id}", headers=AUTH).json()
        if j["status"] != "running":
            assert j["status"] == "done", j
            return j  # type: ignore[no-any-return]
        time.sleep(0.2)
    raise AssertionError("job timed out")


@pytest.fixture(scope="module")
def proj(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("w9api")
    shutil.copytree(ROOT / "config", root / "config")
    cf = str(root / "config" / "yourtradinghelp.yaml")
    r = CliRunner()
    assert r.invoke(cli_app, ["init", "--config", cf]).exit_code == 0
    syms = "SPY,AAPL,NVDA,MSFT"
    assert (
        r.invoke(
            cli_app, ["fetch", "--symbols", syms, "--source", "synthetic", "--config", cf]
        ).exit_code
        == 0
    )
    s = r.invoke(cli_app, ["scan", "--profile", PID, "--config", cf])
    assert s.exit_code == 0, s.output
    assert r.invoke(cli_app, ["pairs", "screen", "--profile", PID, "--config", cf]).exit_code == 0
    return root


def _set_paper(root: Path, **paper: Any) -> None:
    c = root / "config" / "yourtradinghelp.yaml"
    raw = yaml.safe_load(c.read_text(encoding="utf-8"))
    raw["paper"] = {**raw.get("paper", {}), **paper}
    c.write_text(yaml.safe_dump(raw), encoding="utf-8")
    p = root / "config" / "profiles.yaml"
    prof = yaml.safe_load(p.read_text(encoding="utf-8"))
    prof["profiles"][PID]["paper_enabled"] = bool(paper.get("enabled"))
    p.write_text(yaml.safe_dump(prof), encoding="utf-8")


@pytest.fixture()
def client(proj: Path) -> Iterator[TestClient]:
    _set_paper(proj, enabled=False, profiles=[], broker="local")
    app = create_app(
        proj / "data",
        proj / "config" / "yourtradinghelp.yaml",
        token=TOKEN,
        allowed_hosts=["testserver"],
    )
    with TestClient(app) as c:
        yield c


def test_portfolio_plan_route(client: TestClient) -> None:
    j = client.get(f"{V1}/portfolio/plan?profile={PID}", headers=AUTH).json()
    assert j["profile"] == PID and "weights" in j and "clusters" in j
    assert j["gross"] <= j["caps"]["max_gross"] + 1e-9 and j["violations"] == []
    assert client.get(f"{V1}/portfolio/plan?profile=nope", headers=AUTH).status_code == 404
    assert client.get(f"{V1}/portfolio/plan").status_code == 401


def test_portfolio_plan_cli(proj: Path) -> None:
    r = CliRunner().invoke(
        cli_app,
        [
            "portfolio",
            "plan",
            "--profile",
            PID,
            "--config",
            str(proj / "config" / "yourtradinghelp.yaml"),
        ],
    )
    assert r.exit_code == 0, r.output
    assert "caps respected: yes" in r.output and "est vol" in r.output


def test_robustness_run_and_read(client: TestClient) -> None:
    r = client.post(f"{V1}/backtest/robustness", headers=AUTH, json={
        "symbol": "SPY", "strategy_key": "sma_cross@20_50", "grid": "fast=10:30:10,slow=40:80:20", "profile": PID})  # fmt: skip
    assert r.status_code == 202
    rid = _wait(client, r.json()["job_id"])["result_ref"]
    one = client.get(f"{V1}/backtest/robustness/{rid}", headers=AUTH).json()
    assert one["symbol"] == "SPY" and one["names"] == ["fast", "slow"] and len(one["sharpe"]) == 3
    assert any(
        x["run_id"] == rid
        for x in client.get(f"{V1}/backtest/robustness?symbol=SPY", headers=AUTH).json()["runs"]
    )
    assert (
        client.post(
            f"{V1}/backtest/robustness",
            headers=AUTH,
            json={"symbol": "SPY", "strategy_key": "x", "grid": "bad"},
        ).status_code
        == 422
    )


def test_portfolio_backtest_and_regime_compare_jobs(client: TestClient) -> None:
    r = client.post(f"{V1}/backtest/portfolio", headers=AUTH, json={"profile": PID})
    _wait(client, r.json()["job_id"])
    res = client.get(f"{V1}/backtest/portfolio/{r.json()['job_id']}", headers=AUTH).json()["result"]
    assert (
        res["violations"] == 0
        and {"full", "validation", "oos"} <= set(res["slices"])
        and res["equity"]
    )
    r2 = client.post(f"{V1}/regime/compare", headers=AUTH, json={"profile": PID})
    _wait(client, r2.json()["job_id"])
    res2 = client.get(f"{V1}/regime/compare/{r2.json()['job_id']}", headers=AUTH).json()["result"]
    assert res2["winner"] in ("rules", "hmm") and res2["rows"]


def test_pair_series(client: TestClient) -> None:
    pairs = client.get(f"{V1}/pairs?profile={PID}", headers=AUTH).json()["pairs"]
    assert pairs
    j = client.get(f"{V1}/pairs/{pairs[0]['pair_id']}/series", headers=AUTH).json()
    assert j["series"] and {"spread", "z", "beta"} <= set(j["series"][0])
    assert client.get(f"{V1}/pairs/nope/series", headers=AUTH).status_code == 404


def test_paper_is_off_by_default(client: TestClient) -> None:
    j = client.get(f"{V1}/paper/status", headers=AUTH).json()
    assert j["enabled"] is False and j["running"] is False
    assert client.post(f"{V1}/paper/start", headers=AUTH).status_code == 409
    assert client.get(f"{V1}/paper/orders", headers=AUTH).status_code == 409


def test_paper_session_through_the_api(proj: Path) -> None:
    _set_paper(proj, enabled=True, profiles=[PID], broker="local")
    app = create_app(
        proj / "data",
        proj / "config" / "yourtradinghelp.yaml",
        token=TOKEN,
        allowed_hosts=["testserver"],
    )
    with TestClient(app) as c:
        assert c.get(f"{V1}/paper/status", headers=AUTH).json()["running"] is False
        assert c.post(f"{V1}/paper/start", headers=AUTH).json()["running"] is True
        assert "orders" in c.get(f"{V1}/paper/orders", headers=AUTH).json()
        assert c.get(f"{V1}/paper/positions", headers=AUTH).status_code == 200
        k = c.post(f"{V1}/paper/kill", headers=AUTH, json={"reason": "api test"}).json()
        assert k["tripped"] and k["flattened"]
        st = c.get(f"{V1}/paper/status", headers=AUTH).json()
        assert st["tripped"] and "api test" in st["kill_reason"]
        assert c.post(f"{V1}/paper/start", headers=AUTH).status_code == 409  # tripped: reset first
        assert (
            c.post(f"{V1}/paper/reset", headers=AUTH, json={"by": "tester"}).json()["tripped"]
            is False
        )
        assert c.post(f"{V1}/paper/start", headers=AUTH).json()["running"] is True
        ev = c.get(f"{V1}/paper/events", headers=AUTH).json()["events"]
        assert any(e["type"] == "kill" for e in ev)
        assert c.get(f"{V1}/paper/tracking", headers=AUTH).status_code == 200


def test_alpaca_without_keys_builds_no_broker_and_touches_no_network(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket
    import urllib.request

    _set_paper(proj, enabled=True, profiles=[PID], broker="alpaca_paper")
    for k in ("ALPACA_KEY_ID", "ALPACA_SECRET"):
        monkeypatch.delenv(k, raising=False)
    calls: list[object] = []
    real_connect = socket.socket.connect

    def guarded(
        self: socket.socket, addr: Any
    ) -> Any:  # the event loop's own loopback pair is fine
        if isinstance(addr, tuple) and addr[0] in ("127.0.0.1", "::1", "localhost"):
            return real_connect(self, addr)
        calls.append(addr)
        raise AssertionError("network call attempted")

    def boom(*a: object, **k: object) -> None:
        calls.append(a)
        raise AssertionError("network call attempted")

    monkeypatch.setattr(socket.socket, "connect", guarded)
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    app = create_app(
        proj / "data",
        proj / "config" / "yourtradinghelp.yaml",
        token=TOKEN,
        allowed_hosts=["testserver"],
    )
    with TestClient(app) as c:
        j = c.get(f"{V1}/paper/status", headers=AUTH).json()
        assert j["running"] is False and "no Alpaca paper keys" in j["error"]
        assert c.post(f"{V1}/paper/start", headers=AUTH).status_code == 409
        assert c.get(f"{V1}/paper/orders", headers=AUTH).status_code == 409
    assert calls == []


def test_indicator_scorecard_job_route_and_cli(client: TestClient, proj: Path) -> None:
    r = client.post(f"{V1}/indicators/scorecard?symbol=SPY&profile={PID}", headers=AUTH)
    assert r.status_code == 202
    _wait(client, r.json()["job_id"], timeout=600)
    j = client.get(
        f"{V1}/indicators/scorecard?symbol=SPY&profile={PID}&horizon=5", headers=AUTH
    ).json()
    assert j["slice"] == "validation" and j["n_trials"] > 100 and j["expected_best_ic"] > 0
    row = j["rows"][0]
    assert {"output", "horizon", "ic", "hit_rate", "stability", "uniqueness"} <= set(row)
    assert all(
        abs(a["ic"]) >= abs(b["ic"]) - 1e-12 for a, b in zip(j["rows"], j["rows"][1:], strict=False)
    )
    assert client.get(f"{V1}/indicators/scorecard?symbol=SPY", headers={}).status_code == 401
