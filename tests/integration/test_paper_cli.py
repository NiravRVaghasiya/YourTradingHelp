"""`yth paper ...` (spec 8.1): status, start, kill with no engine and with a hung engine."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from yourtradinghelp.cli import app
from yourtradinghelp.data.lock import EngineLock
from yourtradinghelp.data.store import Store
from yourtradinghelp.paper.state import kill_flag_path

runner = CliRunner()
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def project(tmp_path: Path) -> Iterator[Path]:
    root = tmp_path / "proj"
    shutil.copytree(ROOT / "config", root / "config")
    c = root / "config" / "yourtradinghelp.yaml"
    raw = yaml.safe_load(c.read_text(encoding="utf-8"))
    raw["paper"] = {
        **raw.get("paper", {}),
        "enabled": True,
        "profiles": ["swing_equity"],
        "broker": "local",
    }
    c.write_text(yaml.safe_dump(raw), encoding="utf-8")
    p = root / "config" / "profiles.yaml"
    prof = yaml.safe_load(p.read_text(encoding="utf-8"))
    prof["profiles"]["swing_equity"]["paper_enabled"] = True
    p.write_text(yaml.safe_dump(prof), encoding="utf-8")
    assert runner.invoke(app, ["init", "--config", str(c)]).exit_code == 0
    yield root


def _cfg(root: Path) -> str:
    return str(root / "config" / "yourtradinghelp.yaml")


def _ledger_with_position(root: Path) -> Path:
    p = root / "data" / "paper_local_broker.json"
    p.write_text(
        json.dumps({
            "cash": 99_000.0, "positions": {"SPY": {"qty": 10.0, "avg_px": 100.0}},
            "orders": {}, "marks": {"SPY": 100.0}, "n": 0,
        }),
        encoding="utf-8",
    )  # fmt: skip
    return p


def test_status_reports_the_account_and_limits(project: Path) -> None:
    r = runner.invoke(app, ["paper", "status", "--config", _cfg(project)])
    assert r.exit_code == 0, r.output
    assert (
        "broker=local" in r.output and "kill=clear" in r.output and "orders today 0/50" in r.output
    )


def test_start_refuses_when_paper_is_off(project: Path) -> None:
    c = project / "config" / "yourtradinghelp.yaml"
    raw = yaml.safe_load(c.read_text(encoding="utf-8"))
    raw["paper"]["enabled"] = False
    c.write_text(yaml.safe_dump(raw), encoding="utf-8")
    r = runner.invoke(app, ["paper", "start", "--config", str(c)])
    assert r.exit_code != 0 and "paper.enabled" in (r.output + str(r.exception))


def test_kill_without_an_engine_flattens_records_and_blocks(project: Path) -> None:
    ledger = _ledger_with_position(project)
    r = runner.invoke(app, ["paper", "kill", "--config", _cfg(project)])
    assert r.exit_code == 0, r.output
    assert json.loads(ledger.read_text())["positions"]["SPY"]["qty"] == 0.0
    assert kill_flag_path(project / "data").exists()
    with Store.open(project / "data") as st:
        assert st.query_one("SELECT count(*) FROM paper_state WHERE kill_tripped")[0] >= 1  # type: ignore[index]
    r = runner.invoke(app, ["paper", "start", "--config", _cfg(project)])
    assert r.exit_code != 0 and "kill switch" in (r.output + str(r.exception))
    r = runner.invoke(app, ["paper", "reset", "--config", _cfg(project)])
    assert r.exit_code == 0, r.output
    assert not kill_flag_path(project / "data").exists()


def test_kill_with_a_hung_engine_writes_the_flag_flattens_and_never_opens_the_database(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = project / "data"
    ledger = _ledger_with_position(project)
    lock = EngineLock(data)
    lock.acquire(port=1, token_hash="x")  # an engine holds the lock and answers nothing
    try:

        def no_db(*a: object, **k: object) -> None:
            raise AssertionError("the database was opened while the engine held the lock")

        monkeypatch.setattr(Store, "open", no_db)
        r = runner.invoke(app, ["paper", "kill", "--config", _cfg(project)])
        assert r.exit_code == 0, r.output
        assert "did not answer" in r.output and "kill.flag written" in r.output
        assert kill_flag_path(data).exists()
        assert json.loads(ledger.read_text())["positions"]["SPY"]["qty"] == 0.0
        # other data commands refuse and name the engine's pid
        r2 = runner.invoke(app, ["paper", "status", "--config", _cfg(project)])
        assert r2.exit_code == 3 and "does not answer" in r2.output
    finally:
        lock.release()
    monkeypatch.undo()
    # the engine records the kill at its next start, from the flag
    from tests.paper_helpers import PID, make_engine, make_world  # noqa: F401
    from yourtradinghelp.core.config import load_config, load_instruments
    from yourtradinghelp.paper.engine import PaperEngine
    from yourtradinghelp.paper.factory import make_local_broker
    from yourtradinghelp.profiles.loader import load_profiles

    cfg = load_config(_cfg(project))
    profs = load_profiles(project / "config" / "profiles.yaml")
    inst = load_instruments(project / "config" / "instruments.yaml")
    with Store.open(data) as st:
        eng = PaperEngine(st, cfg, profs, make_local_broker(cfg, profs, inst, data, st), data)
        eng.recover()
        assert eng.state.is_tripped()
        assert st.query_one("SELECT count(*) FROM paper_state WHERE kill_tripped")[0] >= 1  # type: ignore[index]
