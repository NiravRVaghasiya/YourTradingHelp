"""Week 5 routes: XTB import, trades, context snapshot."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from yourtradinghelp.api.main import create_app
from yourtradinghelp.cli import app as cli_app

TOKEN = "t-123"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ROOT = Path(__file__).resolve().parents[2]
V1 = "/api/v1"
CSV = (
    "Symbol;Type;Volume;Open time;Open price;Close time;Close price;Commission\n"
    "SPY;BUY;1;02.03.2022 10:15:00;400,5;04.03.2022 16:00:00;405;-1\n"
)


@pytest.fixture()
def client(tmp_path: Path):  # type: ignore[no-untyped-def]
    shutil.copytree(ROOT / "config", tmp_path / "config")
    cf = tmp_path / "config" / "yourtradinghelp.yaml"
    assert CliRunner().invoke(cli_app, ["init", "--config", str(cf)]).exit_code == 0
    app = create_app(tmp_path / "data", cf, token=TOKEN, allowed_hosts=["testserver"])
    with TestClient(app) as c:
        yield c


def test_import_then_read_trades(client: Any) -> None:
    h = {**AUTH, "Content-Type": "text/csv"}
    r = client.post(f"{V1}/import/xtb", headers=h, content=CSV.encode())
    assert r.status_code == 200 and r.json() == {"rows": 2, "added": 2, "symbols": ["SPY"]}
    assert client.post(f"{V1}/import/xtb", headers=h, content=CSV.encode()).json()["added"] == 0
    t = client.get(f"{V1}/trades?symbol=SPY", headers=AUTH).json()["trades"]
    assert [x["side"] for x in t] == ["BUY", "SELL"] and t[0]["price"] == 400.5
    assert client.get(f"{V1}/trades?symbol=QQQ", headers=AUTH).json() == {"trades": []}


def test_import_rejects_unmapped_columns_and_needs_a_token(client: Any) -> None:
    r = client.post(f"{V1}/import/xtb", headers=AUTH, content=b"a,b\n1,2\n")
    assert r.status_code == 422 and "column_map" in r.json()["detail"]
    assert client.post(f"{V1}/import/xtb", content=CSV.encode()).status_code == 401
    assert client.get(f"{V1}/trades").status_code == 401


def test_context_route_names_what_is_missing(client: Any) -> None:
    j = client.get(f"{V1}/context", headers=AUTH).json()
    assert j["values"] == {} and "VIX" in j["missing"]
