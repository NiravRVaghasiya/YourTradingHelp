"""FastAPI routes, auth, jobs and the WebSocket event bus (spec 8.2, section 10 Security)."""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from typer.testing import CliRunner

from yourtradinghelp.api.jobs import Cancelled, JobContext
from yourtradinghelp.api.main import create_app
from yourtradinghelp.api.schema import build_schema, render
from yourtradinghelp.cli import app as cli_app
from yourtradinghelp.data.lock import EngineBusy

TOKEN = "test-token-123"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ORIGIN = {"Origin": "http://127.0.0.1:8000"}
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("api")
    shutil.copytree(ROOT / "config", root / "config")
    cfg_file = root / "config" / "yourtradinghelp.yaml"
    cfg_file.write_text(
        cfg_file.read_text(encoding="utf-8")
        .replace("primary: yahoo", "primary: synthetic")
        .replace("fallback: stooq", "fallback: null"),
        encoding="utf-8",
    )
    runner = CliRunner()
    assert runner.invoke(cli_app, ["init", "--config", str(cfg_file)]).exit_code == 0
    r = runner.invoke(
        cli_app,
        [
            "fetch",
            "--symbols",
            "SPY,AAPL,NVDA,MSFT",
            "--source",
            "synthetic",
            "--config",
            str(cfg_file),
        ],
    )
    assert r.exit_code == 0, r.output
    return root


@pytest.fixture(scope="module")
def client(project: Path):  # type: ignore[no-untyped-def]
    app = create_app(
        project / "data",
        project / "config" / "yourtradinghelp.yaml",
        token=TOKEN,
        allowed_hosts=["testserver", "127.0.0.1"],
    )
    with TestClient(app) as c:
        yield c


def wait_job(
    c: TestClient, job_id: str, timeout: float = 120.0, auth: dict[str, str] = AUTH
) -> dict[str, Any]:
    end = time.time() + timeout
    while time.time() < end:
        j = c.get(f"/api/v1/jobs/{job_id}", headers=auth).json()
        if j["status"] != "running":
            return j  # type: ignore[no-any-return]
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} did not finish")


def test_health_is_open_and_everything_else_needs_the_token(client: TestClient) -> None:
    h = client.get("/health")
    assert (
        h.status_code == 200
        and h.json()["status"] == "ok"
        and set(h.json()) == {"status", "version"}
    )
    for path in (
        "/api/v1/status",
        "/api/v1/profiles",
        "/api/v1/strategies",
        "/api/v1/bars/SPY",
        "/api/v1/settings",
    ):
        assert client.get(path).status_code == 401, path
        assert client.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/v1/status", headers=AUTH).status_code == 200
    assert (
        client.get("/api/v1/status", headers={"X-YourTradingHelp-Token": TOKEN}).status_code == 200
    )


def test_host_header_allow_list_blocks_dns_rebinding(client: TestClient) -> None:
    assert client.get("/health", headers={"Host": "evil.example"}).status_code == 400


def test_status_profiles_watchlist_strategies(client: TestClient) -> None:
    s = client.get("/api/v1/status", headers=AUTH).json()
    assert (
        s["mode"] == "local"
        and s["data"]["SPY"]["bars"] > 2000
        and s["data"]["SPY"]["last_close_ts"].endswith("Z")
    )
    pr = client.get("/api/v1/profiles", headers=AUTH).json()
    assert {"swing_equity", "position_etf", "swing_fx", "day_equity"} <= {
        p["id"] for p in pr
    } and any(p["active"] for p in pr)
    w = client.get("/api/v1/watchlist", headers=AUTH).json()
    assert "SPY" in w["watchlist"] and w["instruments"]["SPY"]["calendar"] == "xnys"
    st = client.get("/api/v1/strategies", headers=AUTH).json()
    keys = {x["key"] for x in st}
    assert {
        "sma_cross@20_50",
        "tsmom_12_1",
        "lgbm_direction@h1",
        "keltner_squeeze@20",
    } <= keys and len(st) == 32  # 12 + 14-20 (Week 5) + 21-24 (Week 6) + 25-33 (Week 7)
    assert next(x for x in st if x["id"] == "lgbm_direction")["trainable"] is True


def test_bars_paging_range_and_not_found(client: TestClient) -> None:
    r = client.get("/api/v1/bars/SPY", headers=AUTH, params={"limit": 100}).json()
    assert r["total"] > 2000 and len(r["bars"]) == 100 and r["source"] == "synthetic"
    b = r["bars"][0]
    assert (
        set(b) >= {"ts", "close_ts", "open", "high", "low", "close", "volume"}
        and b["close_ts"] > b["ts"]
    )
    page2 = client.get(
        "/api/v1/bars/SPY", headers=AUTH, params={"limit": 100, "offset": 100}
    ).json()["bars"]
    assert page2[0]["ts"] > r["bars"][-1]["ts"]
    rng = client.get(
        "/api/v1/bars/SPY", headers=AUTH, params={"from": "2020-01-01", "to": "2020-03-31"}
    ).json()
    assert rng["bars"][0]["ts"] >= "2020-01-01" and rng["bars"][-1]["ts"] <= "2020-03-31T23:59:59Z"
    assert client.get("/api/v1/bars/ZZZZ", headers=AUTH).status_code == 404
    assert client.get("/api/v1/bars/SPY", headers=AUTH, params={"limit": 0}).status_code == 422


def test_indicator_series_and_catalog(client: TestClient) -> None:
    r = client.get(
        "/api/v1/indicators/SPY",
        headers=AUTH,
        params={"ids": "sma:20,rsi,macd,rs_line", "from": "2021-01-01", "to": "2021-02-28"},
    ).json()
    assert "indicators" in r, r
    assert set(r["indicators"]) == {"sma@20", "rsi@14", "macd@12_26_9", "rs_line@252"}
    sma = r["indicators"]["sma@20"]
    assert sma["meta"]["pack"] == "core" and sma["meta"]["causal"] is True and sma["warmup"] == 20
    assert len(sma["ts"]) == len(sma["series"]["sma"]) > 20 and sma["ts"][0] >= "2021-01-01"
    full = client.get("/api/v1/indicators/SPY", headers=AUTH, params={"ids": "sma:20"}).json()[
        "indicators"
    ]["sma@20"]
    assert (
        full["series"]["sma"][:19] == [None] * 19 and full["series"]["sma"][19] is not None
    )  # NaN before warmup is null
    assert (
        client.get("/api/v1/indicators/SPY", headers=AUTH, params={"ids": "nope"}).status_code
        == 404
    )
    assert (
        client.get("/api/v1/indicators/SPY", headers=AUTH, params={"ids": "sma:0"}).status_code
        == 422
    )
    cat = client.get("/api/v1/indicators/catalog", headers=AUTH, params={"pack": "pro"}).json()
    assert (
        len(cat) >= 12
        and all(c["pack"] == "pro" for c in cat)
        and all("reference" in c for c in cat)
    )


def test_redundancy_endpoint(client: TestClient) -> None:
    r = client.get("/api/v1/indicators/redundancy", headers=AUTH, params={"symbol": "SPY"}).json()
    assert (
        r["threshold"] == 0.85
        and r["n_outputs"] > 60
        and any("sma.sma" in c and "ema.ema" in c for c in r["clusters"])
    )


def test_scan_job_events_and_signal_routes(client: TestClient) -> None:
    eng = client.app.state.engine  # type: ignore[attr-defined]
    with client.websocket_connect(f"/ws?token={TOKEN}&topics=job.*,signal.*", headers=ORIGIN) as ws:
        assert ws.receive_json()["type"] == "hello"
        r = client.post("/api/v1/scan", headers=AUTH, json={"symbols": ["SPY", "AAPL"]})
        assert r.status_code == 202
        ref = r.json()
        job = wait_job(client, ref["job_id"])
        assert (
            job["status"] == "done"
            and job["result_ref"] == ref["scan_id"]
            and job["progress"] == 1.0
        )
        seen: list[str] = []
        while not {"job.done", "signal.new"} <= set(seen):
            seen.append(ws.receive_json()["type"])
        assert "job.progress" in seen and seen.count("signal.new") >= 1
    types = [e["type"] for e in eng.bus.history]
    assert {"job.progress", "job.done", "signal.new", "bar.new"} <= set(types)
    scan = client.get(f"/api/v1/scans/{ref['scan_id']}", headers=AUTH).json()
    assert scan["status"] == "done" and {s["symbol"] for s in scan["signals"]} == {"SPY", "AAPL"}
    assert len(scan["signals"][0]["votes"]) == 13 and scan["bars_hash"]  # + 29, 30 (Week 7)
    board = client.get("/api/v1/signals", headers=AUTH, params={"profile": "swing_equity"}).json()
    assert {s["symbol"] for s in board["signals"]} == {"SPY", "AAPL"} and "votes" not in board[
        "signals"
    ][0]
    sig = client.get("/api/v1/signals/SPY", headers=AUTH).json()
    assert (
        sig["action"] in {"BUY", "SELL", "HOLD"}
        and sig["regime"]
        and sig["votes"][0]["reason"]
        and sig["scan_id"] == ref["scan_id"]
    )
    assert (
        client.get("/api/v1/signals/SPY", headers=AUTH, params={"date": "2001-01-01"}).status_code
        == 404
    )
    assert client.get("/api/v1/scans/nope", headers=AUTH).status_code == 404
    again = client.post("/api/v1/scan", headers=AUTH, json={"symbols": ["SPY", "AAPL"]}).json()
    assert again["scan_id"] == ref["scan_id"]  # the same bar reuses the scan id
    wait_job(client, again["job_id"])


def test_websocket_rejects_bad_origin_and_bad_token(client: TestClient) -> None:
    for url, hdr in (
        (f"/ws?token={TOKEN}", {"Origin": "http://evil.example"}),
        ("/ws?token=wrong", ORIGIN),
        ("/ws", ORIGIN),
    ):
        with pytest.raises(WebSocketDisconnect), client.websocket_connect(url, headers=hdr) as ws:
            ws.receive_json()


def test_backtest_job_run_and_leaderboard(client: TestClient) -> None:
    r = client.post(
        "/api/v1/backtest",
        headers=AUTH,
        json={"symbol": "SPY", "strategy_keys": ["sma_cross@20_50", "macd_cross"]},
    )
    assert r.status_code == 202
    job = wait_job(client, r.json()["job_id"])
    assert job["status"] == "done"
    run_ids = job["result_ref"].split(",")
    assert len(run_ids) == 6  # full + validation + oos for each strategy
    run = client.get(f"/api/v1/backtest/{run_ids[0]}", headers=AUTH).json()
    assert (
        run["symbol"] == "SPY"
        and len(run["equity_curve"]) > 100
        and "sharpe" in run["metrics"]
        and run["config_hash"]
    )
    assert client.get("/api/v1/backtest/missing", headers=AUTH).status_code == 404
    lb = client.get("/api/v1/leaderboard", headers=AUTH, params={"symbol": "SPY"}).json()
    assert {x["strategy_key"] for x in lb["rows"]} == {"sma_cross@20_50", "macd_cross@12_26_9"}
    assert all(x["insufficient_evidence"] == (x["n_trades"] < 30) for x in lb["rows"])
    assert (
        lb["multiple_testing"]["trials"] == 2
        and lb["multiple_testing"]["expected_best_of_n_sharpe"] > 0
    )
    assert (
        client.post(
            "/api/v1/backtest", headers=AUTH, json={"symbol": "SPY", "strategy_keys": ["nope@1"]}
        ).status_code
        == 422
    )
    r = client.post(  # unknown symbol: downloaded first (D168), the job fails when none exist
        "/api/v1/backtest", headers=AUTH, json={"symbol": "ZZZZ", "strategy_keys": ["sma_cross"]}
    )
    assert r.status_code == 202
    bad = wait_job(client, r.json()["job_id"])
    assert bad["status"] == "failed" and "bars for ZZZZ" in bad["error"], bad
    assert (
        client.post(
            "/api/v1/backtest", headers=AUTH, json={"symbol": "SPY", "strategy_keys": []}
        ).status_code
        == 422
    )


def test_job_cancel_failure_and_unknown(client: TestClient) -> None:
    eng = client.app.state.engine  # type: ignore[attr-defined]

    def slow(ctx: JobContext) -> str:
        for i in range(200):
            time.sleep(0.02)
            ctx.progress(i / 200, "working")
        return "never"

    jid = eng.runner.submit("scan", {}, slow)
    assert client.delete(f"/api/v1/jobs/{jid}", headers=AUTH).status_code == 202
    assert wait_job(client, jid)["status"] == "cancelled"
    assert client.delete(f"/api/v1/jobs/{jid}", headers=AUTH).status_code == 409  # already finished

    def boom(ctx: JobContext) -> str:
        raise RuntimeError("kaput")

    bad = wait_job(client, eng.runner.submit("scan", {}, boom))
    assert bad["status"] == "failed" and "kaput" in bad["error"]
    assert any(e["type"] == "job.failed" for e in eng.bus.history)
    assert client.get("/api/v1/jobs/none", headers=AUTH).status_code == 404
    assert client.delete("/api/v1/jobs/none", headers=AUTH).status_code == 404
    assert Cancelled  # imported for the contract: raised by ctx.progress after a cancel


def test_regime_endpoint(client: TestClient) -> None:
    r = client.get("/api/v1/regime/SPY", headers=AUTH, params={"limit": 50}).json()
    assert (
        r["method"] == "rules"
        and len(r["series"]) == 50
        and r["current"] == r["series"][-1]["regime"]
    )
    h = client.get("/api/v1/regime/SPY", headers=AUTH, params={"method": "hmm", "limit": 20}).json()
    assert h["method"] == "hmm" and len(h["series"]) == 20  # Week 8: the HMM detector exists
    assert abs(sum(h["probabilities"].values()) - 1.0) < 1e-3
    assert client.get("/api/v1/regime/SPY", headers=AUTH, params={"method": "x"}).status_code == 422
    pairs = client.get("/api/v1/pairs", headers=AUTH).json()
    assert "pairs" in pairs and isinstance(pairs["pairs"], list)


def test_secret_values_never_appear_in_any_response(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FRED_API_KEY", "sup3r-s3cret-value")
    monkeypatch.setenv("GEMINI_API_KEY", "another-s3cret")
    s = client.get("/api/v1/secrets/status", headers=AUTH)
    assert s.json()["FRED_API_KEY"] is True and s.json()["GROQ_API_KEY"] is False
    for path in (
        "/api/v1/secrets/status",
        "/api/v1/settings",
        "/api/v1/status",
        "/api/v1/profiles",
        "/api/v1/watchlist",
    ):
        body = client.get(path, headers=AUTH).text
        assert "sup3cret" not in body and "s3cret" not in body, path
    assert TOKEN not in client.get("/api/v1/settings", headers=AUTH).text


def test_one_engine_per_data_directory_and_cli_token(project: Path) -> None:
    app1 = create_app(
        project / "data2",
        project / "config" / "yourtradinghelp.yaml",
        token="tok-one",
        allowed_hosts=["testserver"],
    )
    app2 = create_app(
        project / "data2",
        project / "config" / "yourtradinghelp.yaml",
        token="tok-two",
        allowed_hosts=["testserver"],
    )
    with TestClient(app1):
        assert (project / "data2" / "cli.token").read_text(encoding="utf-8") == "tok-one"
        with pytest.raises(EngineBusy, match="pid"), TestClient(app2):
            pass


def test_openapi_schema_is_committed_and_in_sync(project: Path) -> None:
    schema = build_schema(project / "data", project / "config" / "yourtradinghelp.yaml")
    committed = (ROOT / "web" / "openapi.json").read_text(encoding="utf-8")
    assert render(schema) == committed, "run `yth openapi` and commit web/openapi.json"
    paths = set(schema["paths"])
    assert (
        "/health" in paths
        and "/api/v1/scan" in paths
        and "/api/v1/backtest/{run_id}" in paths
        and "/api/v1/signals" in paths
    )


def test_sessions_for_shading_and_profile_aware_indicators(client: TestClient) -> None:
    r = client.get(
        "/api/v1/sessions/SPY", headers=AUTH, params={"from": "2021-03-01", "to": "2021-03-31"}
    ).json()
    assert r["calendar"] == "xnys" and r["sessions"]
    first = r["sessions"][0]
    assert first["name"] == "regular" and first["start"].startswith("2021-03-01T14:30")
    assert first["end"].startswith("2021-03-01T21:00")
    assert len(r["sessions"]) == 23  # trading days in March 2021
    assert client.get("/api/v1/sessions/ZZZZ", headers=AUTH).status_code == 404
    ok = client.get(
        "/api/v1/indicators/AAPL", headers=AUTH,
        params={"ids": "rs_sector", "profile": "swing_equity", "from": "2021-06-01"},
    )  # fmt: skip
    assert ok.status_code == 200
    rs = ok.json()["indicators"]["rs_sector@60_260"]["series"]["rs_line"]
    assert any(v is not None for v in rs)  # the benchmark (SPY) came from the shared context
