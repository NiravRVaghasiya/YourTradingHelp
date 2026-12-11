"""Week 4 write routes: settings, secrets, providers, routing, model eval, static app."""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from yourtradinghelp.api.config_io import (
    parse_dotenv,
    secret_name_ok,
    secret_value_problem,
    set_dotenv_value,
)
from yourtradinghelp.api.main import create_app
from yourtradinghelp.cli import app as cli_app
from yourtradinghelp.data.store import Store

TOKEN = "t-123"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ROOT = Path(__file__).resolve().parents[2]
V1 = "/api/v1"


@pytest.fixture()
def env(tmp_path: Path):  # type: ignore[no-untyped-def]
    shutil.copytree(ROOT / "config", tmp_path / "config")
    cf = tmp_path / "config" / "yourtradinghelp.yaml"
    cf.write_text(
        cf.read_text(encoding="utf-8")
        .replace("primary: yahoo", "primary: synthetic")
        .replace("fallback: stooq", "fallback: null"),
        encoding="utf-8",
    )
    assert CliRunner().invoke(cli_app, ["init", "--config", str(cf)]).exit_code == 0
    app = create_app(tmp_path / "data", cf, token=TOKEN, allowed_hosts=["testserver"])
    with TestClient(app) as c:
        app.state.engine.env = {}  # keys saved by the tests never reach os.environ
        yield c, tmp_path, cf


def test_put_settings_merges_validates_and_keeps_a_backup(env: Any) -> None:
    c, root, cf = env
    r = c.put(f"{V1}/settings", headers=AUTH, json={"costs": {"fee_bps": 12}})
    assert r.status_code == 200 and r.json()["costs"]["fee_bps"] == 12
    assert c.get(f"{V1}/settings", headers=AUTH).json()["costs"]["fee_bps"] == 12
    assert yaml.safe_load(cf.read_text(encoding="utf-8"))["costs"]["fee_bps"] == 12
    assert cf.with_suffix(".yaml.bak").is_file()
    assert c.get(f"{V1}/settings", headers=AUTH).json()["costs"]["slippage_bps"] == 5  # merged


def test_put_settings_rejects_invalid_and_leaves_the_file_alone(env: Any) -> None:
    c, root, cf = env
    before = cf.read_text(encoding="utf-8")
    assert c.put(f"{V1}/settings", headers=AUTH, json={"watchlist": []}).status_code == 422
    assert c.put(f"{V1}/settings", headers=AUTH, json={"costs": {"fee_bps": -1}}).status_code == 422
    r = c.put(f"{V1}/settings", headers=AUTH, json={"alerts": {"telegram": {"bot_token": "abc"}}})
    assert r.status_code == 422 and "abc" not in r.text  # a literal secret is refused, not echoed
    assert cf.read_text(encoding="utf-8") == before


def test_settings_writes_need_the_token(env: Any) -> None:
    c, _, _ = env
    assert c.put(f"{V1}/settings", json={}).status_code == 401
    assert c.put(f"{V1}/secrets/GROQ_API_KEY", json={"value": "x"}).status_code == 401
    assert c.put(f"{V1}/llm/routing", json={}).status_code == 401
    assert c.post(f"{V1}/llm/eval", json={}).status_code == 401
    assert c.post(f"{V1}/llm/providers", json={"preset": "groq"}).status_code == 401
    assert c.delete(f"{V1}/llm/providers/groq").status_code == 401


def test_put_secret_writes_env_never_echoes_and_updates_status(env: Any) -> None:
    c, root, cf = env
    assert c.get(f"{V1}/secrets/status", headers=AUTH).json()["GROQ_API_KEY"] is False
    secret = "gsk_SECRET value with spaces #and hash"
    r = c.put(f"{V1}/secrets/GROQ_API_KEY", headers=AUTH, json={"value": secret})
    assert r.status_code == 200 and r.json() == {"name": "GROQ_API_KEY", "set": True}
    assert secret not in r.text
    assert c.get(f"{V1}/secrets/status", headers=AUTH).json()["GROQ_API_KEY"] is True
    assert parse_dotenv((root / ".env").read_text(encoding="utf-8"))["GROQ_API_KEY"] == secret
    for path in ("/settings", "/secrets/status", "/llm/providers", "/llm/routing"):
        assert secret not in c.get(f"{V1}{path}", headers=AUTH).text
    assert secret not in cf.read_text(encoding="utf-8")


def test_put_secret_name_allowlist_and_value_rules(env: Any) -> None:
    c, root, _ = env
    put = lambda n, v: c.put(f"{V1}/secrets/{n}", headers=AUTH, json={"value": v})  # noqa: E731
    assert put("PATH", "x").status_code == 400
    assert put("groq_api_key", "x").status_code == 400
    assert put("GROQ_API_KEY", "").status_code == 400
    assert put("GROQ_API_KEY", "a\nb").status_code == 400
    assert put("GROQ_API_KEY", "a\x00b").status_code == 400
    assert put("GROQ_API_KEY", "x" * 513).status_code == 400
    assert put("GROQ_API_KEY", "x" * 512).status_code == 200
    assert put("YOURTRADINGHELP_LLM_MYBOX_API_KEY", "k").status_code == 200  # custom provider key
    assert not (root / "unexpected").exists()


def test_put_secret_mode_rules(env: Any) -> None:
    from yourtradinghelp.secrets_store import KeychainUnavailable, MemoryStore

    c, root, _ = env
    eng = c.app.state.engine  # the run mode is the engine's, not the saved config's
    eng.mode = "hosted"
    r = c.put(f"{V1}/secrets/GROQ_API_KEY", headers=AUTH, json={"value": "x"})
    assert r.status_code == 405 and not (root / ".env").exists()
    eng.mode = "desktop"
    store = MemoryStore()
    eng.keychain = store  # the OS keychain, never a .env file
    r = c.put(f"{V1}/secrets/GROQ_API_KEY", headers=AUTH, json={"value": "x"})
    assert r.status_code == 200 and store.get("GROQ_API_KEY") == "x"
    assert not (root / ".env").exists()

    class NoKeychain:
        def set(self, name: str, value: str) -> None:
            raise KeychainUnavailable("none")

    eng.keychain = NoKeychain()
    assert c.put(f"{V1}/secrets/GROQ_API_KEY", headers=AUTH, json={"value": "x"}).status_code == 501


def test_providers_add_duplicate_remove_and_in_use(env: Any) -> None:
    c, _, cf = env
    r = c.post(f"{V1}/llm/providers", headers=AUTH, json={"preset": "mistral"})
    assert r.status_code == 201 and r.json()["status"] == "no_key"
    assert (
        c.post(f"{V1}/llm/providers", headers=AUTH, json={"preset": "mistral"}).status_code == 409
    )
    assert c.post(f"{V1}/llm/providers", headers=AUTH, json={"preset": "nope"}).status_code == 422
    bad_id = c.post(f"{V1}/llm/providers", headers=AUTH, json={"preset": "mistral", "id": "A b"})
    assert bad_id.status_code == 422
    custom = {"preset": "custom_openai", "id": "mybox", "base_url": "http://localhost:9/v1"}
    assert c.post(f"{V1}/llm/providers", headers=AUTH, json=custom).status_code == 201
    ids = [p["id"] for p in c.get(f"{V1}/llm/providers", headers=AUTH).json()]
    assert "mistral" in ids and "mybox" in ids
    # used by a routing alias: refused
    assert (
        c.put(
            f"{V1}/llm/routing", headers=AUTH, json={"aliases": {"fast": ["mistral/m"]}}
        ).status_code
        == 200
    )
    assert c.delete(f"{V1}/llm/providers/mistral", headers=AUTH).status_code == 409
    assert (
        c.put(
            f"{V1}/llm/routing", headers=AUTH, json={"aliases": {"fast": ["mybox/m"]}}
        ).status_code
        == 200
    )
    assert c.delete(f"{V1}/llm/providers/mistral", headers=AUTH).status_code == 200
    assert c.delete(f"{V1}/llm/providers/mistral", headers=AUTH).status_code == 404
    assert c.delete(f"{V1}/llm/providers/demo", headers=AUTH).status_code == 409
    assert "mistral" not in [p["id"] for p in c.get(f"{V1}/llm/providers", headers=AUTH).json()]
    assert (
        "mistral" not in cf.read_text(encoding="utf-8").split("providers:")[1].split("aliases")[0]
    )


def test_custom_provider_without_base_url_is_refused(env: Any) -> None:
    c, _, cf = env
    before = cf.read_text(encoding="utf-8")
    r = c.post(f"{V1}/llm/providers", headers=AUTH, json={"preset": "custom_openai", "id": "x"})
    assert r.status_code == 422
    assert cf.read_text(encoding="utf-8") == before


def test_put_routing_validates_and_returns_the_resolved_table(env: Any) -> None:
    c, _, _ = env
    ok = {
        "local_only": True,
        "aliases": {"fast": ["demo/template"]},
        "agents": {"critic": "fast"},
        "budget": {"monthly_cap": 5},
    }
    r = c.put(f"{V1}/llm/routing", headers=AUTH, json=ok)
    assert r.status_code == 200 and {"local_only", "aliases", "agents", "budget"} <= set(
        r.json()["saved"]
    )
    g = c.get(f"{V1}/llm/routing", headers=AUTH).json()
    assert g["local_only"] is True and g["agents"]["critic"] == "fast"
    assert g["budget"]["monthly_cap"] == 5 and g["budget"]["currency"] == "PLN"  # budget merged
    put = lambda b: c.put(f"{V1}/llm/routing", headers=AUTH, json=b).status_code  # noqa: E731
    assert put({"aliases": {"fast": ["no-slash"]}}) == 422
    assert put({"agents": {"ghost": "fast"}}) == 422
    assert put({"agents": {"critic": "nonexistent_alias"}}) == 422
    assert put({"budget": {"monthly_cap": -1}}) == 422
    assert put({"router": "bogus"}) == 422


def _wait(c: TestClient, jid: str) -> dict[str, Any]:
    end = time.time() + 300
    while time.time() < end:
        j = c.get(f"{V1}/jobs/{jid}", headers=AUTH).json()
        if j["status"] != "running":
            return j  # type: ignore[no-any-return]
        time.sleep(0.3)
    raise AssertionError("eval job did not finish")


def test_eval_job_feeds_the_model_leaderboard(env: Any) -> None:
    c, _, _ = env
    assert c.get(f"{V1}/llm/eval", headers=AUTH).json() == {"rows": []}
    assert c.post(f"{V1}/llm/eval", headers=AUTH, json={"models": ["ghost/x"]}).status_code == 422
    assert c.post(f"{V1}/llm/eval", headers=AUTH, json={"models": []}).status_code == 422
    r = c.post(f"{V1}/llm/eval", headers=AUTH, json={"models": ["fake"]})
    assert r.status_code == 202
    job = _wait(c, r.json()["job_id"])
    assert job["status"] == "done", job
    rows = c.get(f"{V1}/llm/eval", headers=AUTH).json()["rows"]
    assert len(rows) == 4 and set(job["result_ref"].split(",")) == {x["run_id"] for x in rows}
    assert all(x["all_targets_met"] for x in rows)
    one = c.get(f"{V1}/llm/eval/{rows[0]['run_id']}", headers=AUTH).json()
    assert one["full"]["grounding_rate"] >= 0.98 and one["prompt_versions"]
    assert c.get(f"{V1}/llm/eval/nope", headers=AUTH).status_code == 404


def test_usage_carries_the_budget_meter_fields(env: Any) -> None:
    c, _, _ = env
    u = c.get(f"{V1}/llm/usage", headers=AUTH).json()
    assert u["briefs_today"] == 0 and u["max_briefs_per_day"] == 60 and u["usd_rate"] > 0


def test_explain_answers_a_jobref(env: Any) -> None:
    c, _, _ = env
    r = c.post(f"{V1}/explain/SPY", headers=AUTH)
    assert r.status_code == 404  # no signal yet: the error path is unchanged
    schema = c.get("/openapi.json").json()
    ref = schema["paths"][f"{V1}/explain/{{symbol}}"]["post"]["responses"]["202"]["content"]
    assert ref["application/json"]["schema"]["$ref"].endswith("/JobRef")


# ---- config_io -------------------------------------------------------------------------------
def test_dotenv_roundtrip_keeps_other_lines(tmp_path: Path) -> None:
    f = tmp_path / ".env"
    f.write_text("# keep me\nA=1\nB=\n# GROQ_API_KEY=old\n", encoding="utf-8")
    set_dotenv_value(f, "B", 'va"l\\ue # x')
    set_dotenv_value(f, "GROQ_API_KEY", "plain-key_1")
    set_dotenv_value(f, "B", "second")
    text = f.read_text(encoding="utf-8")
    assert text.startswith("# keep me\nA=1\nB=second\n# GROQ_API_KEY=old\n")
    assert parse_dotenv(text)["GROQ_API_KEY"] == "plain-key_1"
    set_dotenv_value(f, "B", 'va"l\\ue # x')
    assert parse_dotenv(f.read_text(encoding="utf-8"))["B"] == 'va"l\\ue # x'


def test_secret_rules() -> None:
    assert secret_name_ok("HF_TOKEN", ["HF_TOKEN"]) and not secret_name_ok("HOME", ["HF_TOKEN"])
    assert secret_name_ok("YOURTRADINGHELP_LLM_A_B_API_KEY", []) and not secret_name_ok(
        "YOURTRADINGHELP_LLM__KEY", []
    )
    assert secret_value_problem("ok") is None and secret_value_problem("a\tb")


# ---- store migration -----------------------------------------------------------------------
def test_store_widens_old_job_kind_check(tmp_path: Path) -> None:
    with Store.open(tmp_path / "d") as st:
        st.execute("CREATE TABLE jobs_probe AS SELECT 1")
        st.execute("DROP TABLE jobs")
        st.execute(
            """CREATE TABLE jobs (job_id VARCHAR PRIMARY KEY,
            kind VARCHAR NOT NULL CHECK (kind IN ('scan','backtest','brief','robustness','scorecard')),
            params JSON, status VARCHAR NOT NULL, progress DOUBLE, result_ref VARCHAR, error VARCHAR,
            created_at TIMESTAMP, finished_at TIMESTAMP)"""
        )
        st.create_job("old1", "scan", {})
        st._widen_job_kinds()
        st.create_job("new1", "eval", {})
        assert st.query_one("SELECT count(*) FROM jobs")[0] == 2  # type: ignore[index]


# ---- static app ---------------------------------------------------------------------------
def test_engine_serves_the_built_app_or_says_it_is_missing(tmp_path: Path) -> None:
    root = tmp_path / "p"
    shutil.copytree(ROOT / "config", root / "config")
    cf = root / "config" / "yourtradinghelp.yaml"
    assert CliRunner().invoke(cli_app, ["init", "--config", str(cf)]).exit_code == 0
    dist = root / "web" / "dist"
    app = create_app(root / "data", cf, token=TOKEN, allowed_hosts=["testserver"], web_dir=dist)
    with TestClient(app) as c:
        r = c.get("/")
        assert r.status_code == 503 and "not been built" in r.text
        dist.mkdir(parents=True)
        (dist / "index.html").write_text("<html>app</html>", encoding="utf-8")
        (dist / "assets").mkdir()
        (dist / "assets" / "a.js").write_text("1", encoding="utf-8")
        (root / "secret.txt").write_text("nope", encoding="utf-8")
        assert c.get("/").text == "<html>app</html>"
        assert c.get("/ticker/SPY").text == "<html>app</html>"  # client-side route
        assert c.get("/assets/a.js").text == "1"
        assert "nope" not in c.get("/../secret.txt").text
        assert "nope" not in c.get("/%2e%2e/secret.txt").text
        assert c.get("/health").json()["status"] == "ok"  # API routes still win
        assert c.get(f"{V1}/status").status_code == 401
        assert c.get(f"{V1}/nothing", headers=AUTH).status_code == 404
