"""A fresh install scans with no CLI step (D166): the scan downloads its bars first."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.integration.test_api import AUTH, ROOT, TOKEN, wait_job
from yourtradinghelp.api.main import create_app


@pytest.mark.auto_fetch
def test_scan_on_an_empty_store_fetches_then_scans(tmp_path: Path) -> None:
    shutil.copytree(ROOT / "config", tmp_path / "config")
    cfg = tmp_path / "config" / "yourtradinghelp.yaml"
    text = cfg.read_text(encoding="utf-8")
    cfg.write_text(
        text.replace("primary: yahoo", "primary: synthetic").replace(
            "fallback: stooq", "fallback: null"
        ),
        encoding="utf-8",
    )  # synthetic: offline, so the download path runs without network
    app = create_app(tmp_path / "data", cfg, token=TOKEN, allowed_hosts=["testserver"])
    with TestClient(app) as c:
        r = c.post(
            "/api/v1/scan", headers=AUTH, json={"symbols": ["SPY", "AAPL"], "explain": False}
        )
        assert r.status_code == 202, r.text  # was 409 "run: yth fetch" on an empty store
        job = wait_job(c, r.json()["job_id"])
        assert job["status"] == "done", job
        scan = c.get(f"/api/v1/scans/{job['result_ref']}", headers=AUTH).json()
        assert scan["status"] == "done" and {s["symbol"] for s in scan["signals"]} == {
            "SPY",
            "AAPL",
        }


class _Offline:
    name = "yahoo"

    def fetch(self, *a: object, **k: object) -> None:
        from yourtradinghelp.data.base import AdapterError

        raise AdapterError("offline")


@pytest.mark.auto_fetch
def test_a_failed_download_still_scans_on_stored_bars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shutil.copytree(ROOT / "config", tmp_path / "config")
    cfg = tmp_path / "config" / "yourtradinghelp.yaml"
    cfg.write_text(
        cfg.read_text(encoding="utf-8").replace("primary: yahoo", "primary: synthetic"),
        encoding="utf-8",
    )
    app = create_app(tmp_path / "data", cfg, token=TOKEN, allowed_hosts=["testserver"])
    with TestClient(app) as c:
        body = {"symbols": ["SPY", "AAPL"]}
        assert c.post("/api/v1/fetch", headers=AUTH, json=body).json()["failed"] == 0
        bad = c.post("/api/v1/fetch", headers=AUTH, json={**body, "source": "yahooo"})
        assert bad.status_code == 422  # a typo is refused with a reason, not a 500
        monkeypatch.setattr("yourtradinghelp.cli.make_adapter", lambda *a, **k: _Offline())
        r = c.post("/api/v1/scan", headers=AUTH, json={**body, "explain": False})
        job = wait_job(c, r.json()["job_id"])
        assert job["status"] == "done", job  # the download failed; the stored bars were scanned


@pytest.mark.auto_fetch
def test_backtest_lab_downloads_a_symbol_it_has_not_seen(tmp_path: Path) -> None:
    shutil.copytree(ROOT / "config", tmp_path / "config")
    cfg = tmp_path / "config" / "yourtradinghelp.yaml"
    cfg.write_text(
        cfg.read_text(encoding="utf-8").replace("primary: yahoo", "primary: synthetic"),
        encoding="utf-8",
    )
    app = create_app(tmp_path / "data", cfg, token=TOKEN, allowed_hosts=["testserver"])
    with TestClient(app) as c:
        body = {"symbol": "MSFT", "strategy_keys": ["sma_cross@20_50"]}
        r = c.post("/api/v1/backtest", headers=AUTH, json=body)
        assert r.status_code == 202, r.text  # was 404 "no bars for MSFT" (D168)
        job = wait_job(c, r.json()["job_id"])
        assert job["status"] == "done" and job["result_ref"], job
        seen: list[tuple[float, str]] = []
        app.state.engine.fetch_bars(["AAPL", "NVDA"], "1d", lambda f, m: seen.append((f, m)))
        assert seen == [
            (0.0, "downloading market data: AAPL"),
            (0.5, "downloading market data: NVDA"),
        ]
