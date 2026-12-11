"""Scan -> briefs -> alerts end to end on synthetic data and fake providers (spec 12, Week 3 exit)."""

from __future__ import annotations

import shutil
import socket
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from yourtradinghelp.agents.briefs import brief_trace, get_brief, latest_brief, load_macro
from yourtradinghelp.agents.factory import make_router
from yourtradinghelp.agents.llm.fake import FakeTransport, Faults
from yourtradinghelp.alerts.dispatcher import CaptureChannel, Dispatcher
from yourtradinghelp.backtest.runner import run_symbol
from yourtradinghelp.cli import app
from yourtradinghelp.core.config import LlmCfg, load_config
from yourtradinghelp.data.news.collect import collect_news
from yourtradinghelp.data.store import Store
from yourtradinghelp.pipeline import run_pipeline
from yourtradinghelp.profiles.loader import load_profiles
from yourtradinghelp.strategies.registry import get_strategy

runner = CliRunner()
SYMS = ["SPY", "AAPL", "NVDA", "MSFT"]
LLM = {
    "providers": [{"id": "cloud", "preset": "groq"}, {"id": "local", "preset": "ollama"}],
    "aliases": {"fast": ["cloud/small", "local/tiny"], "strong": ["cloud/big", "local/tiny"]},
    "max_briefs_per_scan": 3,
}


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("projw3")
    shutil.copytree(Path(__file__).resolve().parents[2] / "config", root / "config")
    cfg = str(root / "config" / "yourtradinghelp.yaml")
    assert runner.invoke(app, ["init", "--config", cfg]).exit_code == 0
    r = runner.invoke(
        app, ["fetch", "--symbols", ",".join(SYMS), "--source", "synthetic", "--config", cfg]
    )
    assert r.exit_code == 0, r.output
    return root


def setup(project: Path, **llm: Any) -> tuple[Any, Any]:
    cfg = load_config(project / "config" / "yourtradinghelp.yaml")
    cfg = cfg.model_copy(update={
        "data": cfg.data.model_copy(update={"primary": "synthetic", "fallback": None}),
        "llm": LlmCfg.model_validate({**LLM, **llm}),
    })  # fmt: skip
    return cfg, load_profiles(project / "config" / "profiles.yaml")["swing_equity"]


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> None:
        raise AssertionError("network used")

    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "create_connection", boom)


def test_daily_scan_sends_an_alert_with_a_grounded_eight_agent_brief_within_budget(
    project: Path,
) -> None:
    cfg, prof = setup(project)
    t1, t2 = datetime(2021, 5, 31, 23, tzinfo=UTC), datetime(2021, 6, 30, 23, tzinfo=UTC)
    chan = CaptureChannel()
    with Store.open(project / "data") as st:
        collect_news(st, SYMS, t2, sources=["synthetic"])
        run_pipeline(st, cfg, prof, symbols=SYMS, now=t1, explain=False)  # baseline scan, silent
        run_symbol(
            st, cfg, prof, get_strategy("sma_cross@20_50"), "SPY"
        )  # gives the Auditor one OOS record
        b = run_pipeline(st, cfg, prof, symbols=SYMS, now=t2, explain=False)
        ts = b.scan.signals[0].ts
        # make every symbol an action change relative to the previous scan, then rerun scan B
        for s in b.scan.signals:
            st.execute(
                "UPDATE ensemble_signals SET action=? WHERE symbol=? AND ts < ?",
                ["SELL" if s.action == "BUY" else "BUY", s.symbol, ts.replace(tzinfo=None)],
            )
        events: list[tuple[str, dict[str, Any]]] = []
        llm = make_router(
            cfg,
            project / "config",
            st,
            env={"GROQ_API_KEY": "x"},
            transport=FakeTransport(),
            sleep=lambda _: None,
        )
        res = run_pipeline(st, cfg, prof, llm=llm, dispatcher=Dispatcher(st, [chan], lambda t, p: events.append((t, p))),
                           symbols=SYMS, now=t2, emit=lambda t, p: events.append((t, p)))  # fmt: skip
        assert not res.scan.baseline and len(res.scan.alerts) == len(SYMS)
        assert len(chan.messages) == len(SYMS)
        # the first briefed symbol ran the 8 agents of Week 3 plus its one market specialist (Week 7)
        briefed = [r for r in res.briefs.values() if not r.budget_limited]
        assert len(briefed) == cfg.llm.max_briefs_per_scan
        eight = {"orchestrator", "analyst", "risk", "critic", "brief", "news", "macro", "auditor"}
        first = next(r for r in briefed if set(r.agents_called) == eight | {"stocks"})
        assert first.grounded and first.brief.grounding_score == 1.0 and first.provider == "cloud"
        assert (
            len([r for r in res.briefs.values() if r.budget_limited])
            == len(SYMS) - cfg.llm.max_briefs_per_scan
        )
        limited = next(r for r in res.briefs.values() if r.budget_limited)
        assert limited.provider == "demo" and limited.agents_called[-1] == "brief"
        # the alert carries the brief and the plan
        msg = next(m for m in chan.messages if first.brief.headline in m)
        assert (
            msg.startswith("[YourTradingHelp] ")
            and "Educational signal, not advice." in msg
            and "[grounded]" in msg
        )
        assert "budget limit" in "\n".join(chan.messages)
        # persistence and read-back
        row = get_brief(st, first.brief_id)
        assert (
            row
            and row["grounded"]
            and row["agents_called"].count("analyst") == 1
            and row["provider"] == "cloud"
        )
        assert latest_brief(st, first.symbol, prof.id) is not None
        tr = brief_trace(st, first.brief_id)
        assert tr and {s["agent"] for s in tr["steps"]} >= {
            "analyst",
            "risk",
            "critic",
            "brief",
            "news",
            "macro",
            "auditor",
        }
        n_steps = st.query_one(
            "SELECT count(*) FROM agent_steps WHERE brief_id=?", [first.brief_id]
        )
        assert n_steps and n_steps[0] == len(tr["steps"])
        assert load_macro(st, prof.id, res.scan.scan_id) is not None
        types = [t for t, _ in events]
        assert {"signal.new", "brief.agent", "brief.done", "alert.sent"} <= set(types)
        usage = st.query_one("SELECT sum(calls) FROM llm_usage_daily")
        assert usage and usage[0] > 0
        # a rerun does not alert twice (dedupe on symbol, ts, action, channel)
        again = run_pipeline(
            st, cfg, prof, llm=llm, dispatcher=Dispatcher(st, [chan]), symbols=SYMS, now=t2
        )
        assert len(chan.messages) == len(SYMS) and {a["status"] for a in again.alerts} == {
            "duplicate"
        }


def test_fallback_across_providers_inside_a_brief(project: Path) -> None:
    cfg, prof = setup(project)
    now = datetime(2021, 6, 30, 23, tzinfo=UTC)
    f = Faults().script("groq", *["500"] * 200)  # the cloud provider is down for the whole run
    with Store.open(project / "data") as st:
        llm = make_router(
            cfg,
            project / "config",
            st,
            env={"GROQ_API_KEY": "x"},
            transport=FakeTransport(f),
            sleep=lambda _: None,
        )
        llm.max_retries = 0
        res = run_pipeline(st, cfg, prof, llm=llm, symbols=["SPY"], now=now)
        r = res.briefs["SPY"]
        assert r.provider == "local" and r.grounded
        assert all(
            s.fallback_from == "cloud/small" or s.fallback_from == "cloud/big"
            for s in r.steps
            if s.status == "fallback"
        )
        assert any(s.status == "fallback" for s in r.steps)


def test_all_providers_down_still_gives_a_template_brief(project: Path) -> None:
    cfg, prof = setup(project)
    now = datetime(2021, 6, 30, 23, tzinfo=UTC)
    f = Faults().script("groq", *["500"] * 200).script("localhost", *["500"] * 200)
    with Store.open(project / "data") as st:
        llm = make_router(
            cfg,
            project / "config",
            st,
            env={"GROQ_API_KEY": "x"},
            transport=FakeTransport(f),
            sleep=lambda _: None,
        )
        llm.max_retries = 0
        r = run_pipeline(st, cfg, prof, llm=llm, symbols=["SPY"], now=now).briefs["SPY"]
        assert r.provider == "demo" and r.grounded and r.brief.headline


def test_local_only_never_calls_the_cloud(project: Path) -> None:
    cfg, prof = setup(project, local_only=True)
    now = datetime(2021, 6, 30, 23, tzinfo=UTC)
    t = FakeTransport()
    with Store.open(project / "data") as st:
        llm = make_router(
            cfg,
            project / "config",
            st,
            env={"GROQ_API_KEY": "x"},
            transport=t,
            sleep=lambda _: None,
        )
        r = run_pipeline(st, cfg, prof, llm=llm, symbols=["SPY"], now=now).briefs["SPY"]
        assert r.provider == "local" and t.calls and all("localhost" in u for u in t.urls())


def test_daily_brief_cap_marks_the_rest_budget_limited(project: Path) -> None:
    cfg0, _ = setup(project)
    now = datetime(2021, 6, 30, 23, tzinfo=UTC)
    with Store.open(project / "data") as st0:
        used = make_router(cfg0, project / "config", st0, env={}).usage.briefs_today("swing_equity")
    # two active profiles share the day equally: allow exactly one more brief for this profile
    cfg, prof = setup(project, max_briefs_per_day=2 * (used + 1), max_briefs_per_scan=10)
    with Store.open(project / "data") as st:
        llm = make_router(
            cfg,
            project / "config",
            st,
            env={"GROQ_API_KEY": "x"},
            transport=FakeTransport(),
            sleep=lambda _: None,
        )
        res = run_pipeline(st, cfg, prof, llm=llm, symbols=SYMS, now=now)
        assert sum(1 for r in res.briefs.values() if not r.budget_limited) == 1
        assert llm.usage.briefs_today(prof.id) >= 1
