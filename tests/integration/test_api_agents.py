"""Week 3 API: briefs, trace, explain, macro, news, agents, LLM read routes, brief.* events."""

from __future__ import annotations

import shutil
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from tradeos.agents.factory import make_router
from tradeos.agents.llm.fake import FakeTransport
from tradeos.api.main import create_app
from tradeos.cli import app as cli_app
from tradeos.core.config import LlmCfg
from tradeos.data.news.collect import collect_news

TOKEN = "t-123"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ORIGIN = {"Origin": "http://127.0.0.1:8000"}
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    root = tmp_path_factory.mktemp("apiagents")
    shutil.copytree(ROOT / "config", root / "config")
    cf = root / "config" / "tradeos.yaml"
    cf.write_text(
        cf.read_text(encoding="utf-8")
        .replace("primary: yahoo", "primary: synthetic")
        .replace("fallback: stooq", "fallback: null"),
        encoding="utf-8",
    )
    runner = CliRunner()
    assert runner.invoke(cli_app, ["init", "--config", str(cf)]).exit_code == 0
    r = runner.invoke(
        cli_app,
        ["fetch", "--symbols", "SPY,AAPL,NVDA,MSFT", "--source", "synthetic", "--config", str(cf)],
    )
    assert r.exit_code == 0, r.output
    app = create_app(root / "data", cf, token=TOKEN, allowed_hosts=["testserver", "127.0.0.1"])
    with TestClient(app) as c:
        eng = app.state.engine
        collect_news(
            eng.store,
            ["SPY", "AAPL", "NVDA", "MSFT"],
            datetime.now(UTC) - timedelta(days=1) + timedelta(hours=20),
            sources=["synthetic"],
        )
        yield c


def wait_job(c: TestClient, jid: str) -> dict[str, Any]:
    end = time.time() + 180
    while time.time() < end:
        j = c.get(f"/api/v1/jobs/{jid}", headers=AUTH).json()
        if j["status"] != "running":
            return j  # type: ignore[no-any-return]
        time.sleep(0.2)
    raise AssertionError("job did not finish")


def test_new_routes_need_the_token(client: TestClient) -> None:
    for path in (
        "/api/v1/briefs?symbol=SPY",
        "/api/v1/agents",
        "/api/v1/llm/presets",
        "/api/v1/llm/routing",
        "/api/v1/macro",
        "/api/v1/news/SPY",
    ):
        assert client.get(path).status_code == 401
    assert client.post("/api/v1/explain/SPY").status_code == 401


def test_scan_with_explain_writes_briefs_and_emits_brief_events(client: TestClient) -> None:
    with client.websocket_connect(
        f"/ws?token={TOKEN}&topics=brief.*,signal.*,job.done", headers=ORIGIN
    ) as ws:
        assert ws.receive_json()["type"] == "hello"
        r = client.post(
            "/api/v1/scan", json={"symbols": ["SPY", "AAPL"], "explain": True}, headers=AUTH
        )
        assert r.status_code == 202
        j = wait_job(client, r.json()["job_id"])
        assert j["status"] == "done", j
        seen: list[dict[str, Any]] = []
        while not {"job.done", "brief.done"} <= {e["type"] for e in seen}:
            seen.append(ws.receive_json())
    agents = {e["payload"]["agent"] for e in seen if e["type"] == "brief.agent"}
    assert {"analyst", "risk", "critic", "brief"} <= agents
    b = client.get("/api/v1/briefs", params={"symbol": "SPY"}, headers=AUTH)
    assert b.status_code == 200, b.text
    body = b.json()
    assert (
        body["grounded"]
        and body["provider"] == "demo"
        and body["brief"]["headline"].startswith("SPY")
    )
    assert (
        client.get(f"/api/v1/briefs/{body['brief_id']}", headers=AUTH).json()["brief_id"]
        == body["brief_id"]
    )
    tr = client.get(f"/api/v1/briefs/{body['brief_id']}/trace", headers=AUTH).json()
    names = {s["agent"] for s in tr["steps"]}
    assert {"analyst", "risk", "critic", "brief"} <= names
    first = next(s for s in tr["steps"] if s["agent"] == "analyst")
    assert {
        "input_tokens",
        "output_tokens",
        "latency_ms",
        "cost",
        "status",
        "prompt_version",
    } <= set(first)
    assert tr["outputs"]["analyst"]["thesis"]
    assert client.get("/api/v1/briefs/nope", headers=AUTH).status_code == 404
    assert client.get("/api/v1/briefs", params={"symbol": "ZZZ"}, headers=AUTH).status_code == 404


def test_macro_news_agents_and_unknown_inputs(client: TestClient) -> None:
    m = client.get("/api/v1/macro", headers=AUTH)
    assert m.status_code == 200 and m.json()["backdrop"]["output"]["backdrop"]
    n = client.get("/api/v1/news/SPY", params={"days": 30}, headers=AUTH).json()
    assert n["symbol"] == "SPY" and "items" in n
    a = {x["agent"]: x for x in client.get("/api/v1/agents", headers=AUTH).json()}
    assert (
        a["analyst"]["built"]
        and a["critic"]["alias"] == "strong"
        and a["stocks"]["built"] is True  # the four specialists are built in Week 7
        and a["orchestrator"]["prompt_version"] == "rules"
    )
    assert (
        client.post("/api/v1/explain/SPY", params={"agents": "wizard"}, headers=AUTH).status_code
        == 422
    )
    assert client.post("/api/v1/explain/ZZZ", headers=AUTH).status_code == 404


def test_explain_job_returns_a_brief_with_the_chosen_agents(client: TestClient) -> None:
    r = client.post("/api/v1/explain/SPY", params={"agents": "news,auditor"}, headers=AUTH)
    assert r.status_code == 202
    j = wait_job(client, r.json()["job_id"])
    assert j["status"] == "done", j
    b = client.get(f"/api/v1/briefs/{j['result_ref']}", headers=AUTH).json()
    assert {"analyst", "news", "auditor", "risk", "critic", "brief"} <= set(b["agents_called"])


def test_llm_read_routes_never_return_key_values(client: TestClient) -> None:
    eng = client.app.state.engine  # type: ignore[attr-defined]
    cfg2 = eng.cfg.model_copy(update={"llm": LlmCfg.model_validate({
        "providers": [{"id": "cloud", "preset": "groq"}, {"id": "local", "preset": "ollama"}],
        "aliases": {"fast": ["cloud/small", "local/tiny"], "strong": ["cloud/big"]}})})  # fmt: skip
    eng._llm = make_router(
        cfg2,
        eng.config_dir,
        eng.store,
        env={"GROQ_API_KEY": "sk-SECRET-VALUE"},
        transport=FakeTransport(),
    )
    eng.cfg = cfg2
    ps = client.get("/api/v1/llm/presets", params={"search": "local"}, headers=AUTH).json()
    assert any(p["id"] == "ollama" for p in ps) and all("key_env" not in p for p in ps)
    prov = client.get("/api/v1/llm/providers", headers=AUTH)
    assert (
        "SECRET" not in prov.text
        and {p["id"]: p["status"] for p in prov.json()}["cloud"] == "ready"
    )
    t = client.post(
        "/api/v1/llm/providers/cloud/test", params={"model": "small"}, headers=AUTH
    ).json()
    assert t["ok"] and t["mode"] == "json_schema"
    ms = client.get("/api/v1/llm/providers/cloud/models", headers=AUTH).json()
    assert ms[0]["id"] == "fake-small" and ms[0]["context_window"] == 32000
    assert (
        client.post(
            "/api/v1/llm/providers/nope/test", params={"model": "x"}, headers=AUTH
        ).status_code
        == 404
    )
    rt = client.get("/api/v1/llm/routing", headers=AUTH).json()
    assert rt["resolved"][0]["chain"][0]["ref"] == "cloud/small" and "SECRET" not in str(rt)
    u = client.get("/api/v1/llm/usage", headers=AUTH).json()
    assert u["monthly_cap"] == 100 and "by_agent" in u
    # a brief through the fake cloud provider records the provider and a cost-free local-priced step
    r = client.post("/api/v1/explain/AAPL", headers=AUTH)
    j = wait_job(client, r.json()["job_id"])
    assert j["status"] == "done", j
    assert (
        client.get(f"/api/v1/briefs/{j['result_ref']}", headers=AUTH).json()["provider"] == "cloud"
    )
