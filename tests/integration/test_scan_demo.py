"""Scan pipeline, schedule and the offline demo (spec 3.1, 8.1, G5, section 10 Offline)."""

from __future__ import annotations

import shutil
import socket
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from yourtradinghelp.cli import app
from yourtradinghelp.core.config import load_config
from yourtradinghelp.core.ids import scan_id
from yourtradinghelp.data.store import Store
from yourtradinghelp.profiles.loader import load_profiles
from yourtradinghelp.scan import next_scan_instants, run_scan

runner = CliRunner()


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("proj")
    shutil.copytree(Path(__file__).resolve().parents[2] / "config", root / "config")
    cfg = str(root / "config" / "yourtradinghelp.yaml")
    assert runner.invoke(app, ["init", "--config", cfg]).exit_code == 0
    r = runner.invoke(
        app, ["fetch", "--symbols", "SPY,AAPL,NVDA,MSFT", "--source", "synthetic", "--config", cfg]
    )
    assert r.exit_code == 0, r.output
    return root


def _cfg(project: Path):  # type: ignore[no-untyped-def]
    cfg = load_config(project / "config" / "yourtradinghelp.yaml")
    cfg = cfg.model_copy(
        update={"data": cfg.data.model_copy(update={"primary": "synthetic", "fallback": None})}
    )
    return cfg, load_profiles(project / "config" / "profiles.yaml")["swing_equity"]


def test_scan_persists_everything_and_reruns_reuse_the_scan(project: Path) -> None:
    cfg, prof = _cfg(project)
    now = datetime(2021, 6, 30, 23, 0, tzinfo=UTC)
    with Store.open(project / "data") as st:
        r1 = run_scan(st, cfg, prof, symbols=["SPY", "AAPL"], now=now)
        assert r1.baseline and r1.changes == [] and r1.status == "done"
        assert {s.symbol for s in r1.signals} == {"SPY", "AAPL"}
        s = r1.signals[0]
        assert len(s.votes) == len(prof.strategies) and sum(s.weights.values()) == pytest.approx(
            1.0
        )
        assert s.ts == r1.bar_close_ts and s.regime in {
            "TREND_UP",
            "TREND_DOWN",
            "RANGE",
            "HIGH_VOL",
        }
        assert r1.scan_id == scan_id(prof.id, r1.bar_close_ts)  # deterministic id
        counts = lambda t: st.query_one(f"SELECT count(*) FROM {t}")[0]  # type: ignore[index]  # noqa: E731
        n_sig, n_ens = counts("signals"), counts("ensemble_signals")
        assert n_ens == 2 and n_sig == 2 * len(prof.strategies)
        r2 = run_scan(
            st, cfg, prof, symbols=["SPY", "AAPL"], now=now + timedelta(minutes=5)
        )  # catch-up rerun
        assert r2.scan_id == r1.scan_id and not r2.baseline or r2.baseline is False
        assert (
            counts("scans") == 1
            and counts("signals") == n_sig
            and counts("ensemble_signals") == n_ens
        )
        row = st.query_df("SELECT status, bars_hash, config_hash, code_version FROM scans").iloc[0]
        assert (
            row["status"] == "done"
            and len(row["bars_hash"]) == 16
            and len(row["config_hash"]) == 16
        )


def test_scan_sees_only_completed_bars_at_decision_time(project: Path) -> None:
    cfg, prof = _cfg(project)
    with Store.open(project / "data") as st:
        bars = st.read_bars("SPY", "1d", sources=["synthetic"])
        t = bars["close_ts"].iloc[1500]
        just_before = run_scan(
            st, cfg, prof, symbols=["SPY"], now=t.to_pydatetime() + timedelta(seconds=4)
        )
        at_close = run_scan(
            st, cfg, prof, symbols=["SPY"], now=t.to_pydatetime() + timedelta(seconds=5)
        )
        assert (
            just_before.bar_close_ts == bars["close_ts"].iloc[1499].to_pydatetime()
        )  # bar t not visible yet (latency 5 s)
        assert at_close.bar_close_ts == t.to_pydatetime()  # visible from close_ts + latency


def test_change_detection_compares_with_the_previous_scan(project: Path) -> None:
    cfg, prof = _cfg(project)
    with Store.open(project / "data") as st:
        first = run_scan(st, cfg, prof, symbols=["NVDA"], now=datetime(2019, 3, 1, 23, tzinfo=UTC))
        assert first.changes == []  # nothing earlier for this symbol
        seen = [first.signals[0].action]
        last_bar = first.bar_close_ts
        changes = 0
        for day in range(1, 60):
            r = run_scan(
                st,
                cfg,
                prof,
                symbols=["NVDA"],
                now=datetime(2019, 3, 1, 23, tzinfo=UTC) + timedelta(days=day),
            )
            if r.bar_close_ts == last_bar:  # weekend or holiday: same bar, nothing new to compare
                continue
            a = r.signals[0].action
            if a != seen[-1]:
                assert r.changes == [
                    {
                        "symbol": "NVDA",
                        "from": seen[-1],
                        "to": a,
                        "confidence": r.signals[0].confidence,
                    }
                ]
                changes += 1
            else:
                assert r.changes == []
            seen.append(a)
            last_bar = r.bar_close_ts
        assert changes >= 1


def test_too_little_data_is_reported(project: Path) -> None:
    cfg, prof = _cfg(project)
    with Store.open(project / "data") as st, pytest.raises(ValueError, match="enough final bars"):
        run_scan(st, cfg, prof, symbols=["SPY"], now=datetime(2010, 1, 1, tzinfo=UTC))


def test_scan_cli_prints_the_signal_board(project: Path) -> None:
    cfg = project / "config" / "yourtradinghelp.yaml"
    st_cfg = (
        cfg.read_text(encoding="utf-8")
        .replace("primary: yahoo", "primary: synthetic")
        .replace("fallback: stooq", "fallback: null")
    )
    cfg.write_text(st_cfg, encoding="utf-8")
    r = runner.invoke(
        app, ["scan", "--profile", "swing_equity", "--symbols", "MSFT", "--config", str(cfg)]
    )
    assert r.exit_code == 0, r.output
    assert "MSFT" in r.output and "profile=swing_equity" in r.output
    assert runner.invoke(app, ["scan", "--profile", "ghost", "--config", str(cfg)]).exit_code == 2


def test_schedule_instants_are_close_plus_delay_across_clock_changes(project: Path) -> None:
    cfg, prof = _cfg(project)
    now = datetime(2024, 3, 1, tzinfo=UTC)
    got = next_scan_instants(
        prof, cfg, now, count=30
    )  # spans the US (Mar 10) and EU (Mar 31) clock changes
    assert all(inst - close == timedelta(minutes=30) for close, inst in got)
    assert len({i for _, i in got}) == len(got) and [i for _, i in got] == sorted(i for _, i in got)
    over = cfg.model_copy(
        update={"schedule": cfg.schedule.model_copy(update={"scan_time": "22:30"})}
    )
    first = next_scan_instants(prof, over, now, count=2)[0][1]
    assert (first.hour, first.minute) == (21, 30)  # 22:30 Warsaw in winter = 21:30 UTC
    summer = next_scan_instants(prof, over, datetime(2024, 7, 1, tzinfo=UTC), count=1)[0][1]
    assert (summer.hour, summer.minute) == (
        20,
        30,
    )  # CEST: the instant moves by an hour, no wall time stored
    r = runner.invoke(
        app,
        ["schedule", "--config", str(project / "config" / "yourtradinghelp.yaml"), "--count", "2"],
    )
    assert r.exit_code == 0 and "swing_equity" in r.output and "UTC" in r.output


def test_demo_runs_end_to_end_with_networking_disabled(
    tmp_path: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_network(*_a: object, **_k: object) -> None:
        raise AssertionError("demo must not open a network socket")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    cfg = str(project / "config" / "yourtradinghelp.yaml")
    r = runner.invoke(app, ["demo", "--config", cfg, "--data-dir", str(tmp_path / "demo")])
    assert r.exit_code == 0, r.output
    assert (
        "no network" in r.output
        and "brief SPY:" in r.output
        and "9 agents" in r.output  # the 8 of Week 3 plus the Stocks specialist
        and "Educational signal, not advice." in r.output
        and "backtest SPY" in r.output
    )
    assert "buy-and-hold" in r.output and "slices" in r.output
    with Store.open(tmp_path / "demo") as st:
        assert st.query_one("SELECT count(*) FROM ensemble_signals")[0] == 8  # type: ignore[index]  # baseline scan a month earlier + today
        assert st.query_one("SELECT count(*) FROM backtest_runs")[0] >= 3  # type: ignore[index]  # full, validation, oos per strategy`n        assert st.query_one("SELECT count(*) FROM agent_briefs WHERE grounded")[0] == 4  # type: ignore[index]


def test_scan_stores_position_plans_and_respects_gross_limit(project: Path) -> None:
    cfg, prof = _cfg(project)
    now = datetime(2021, 9, 30, 23, 0, tzinfo=UTC)
    with Store.open(project / "data") as st:
        res = run_scan(st, cfg, prof, symbols=["SPY", "AAPL", "NVDA", "MSFT"], now=now)
        rows = st.query_df(
            "SELECT symbol, action, confidence, sizing FROM ensemble_signals WHERE scan_id=?",
            [res.scan_id],
        )
    assert len(rows) == 4
    total = 0.0
    for s in res.signals:
        if s.sizing is None:  # HOLD, SELL on a long-only profile, or confidence < 0.3
            assert s.action != "BUY" or s.confidence < cfg.risk.min_plan_confidence
            continue
        assert s.action == "BUY" and s.confidence >= cfg.risk.min_plan_confidence
        assert 0 < s.sizing.size_pct_equity <= cfg.risk.max_position_pct
        assert s.sizing.stop < s.sizing.entry_ref < s.sizing.target
        total += s.sizing.size_pct_equity
    assert total <= cfg.portfolio.max_gross + 1e-9
    stored = {r["symbol"]: r["sizing"] for _, r in rows.iterrows()}
    for s in res.signals:
        assert (stored[s.symbol] is None) == (s.sizing is None)


def test_second_scan_reports_alert_rule_hits(project: Path) -> None:
    cfg, prof = _cfg(project)
    with Store.open(project / "data") as st:
        run_scan(
            st, cfg, prof, symbols=["SPY", "AAPL"], now=datetime(2021, 3, 31, 23, 0, tzinfo=UTC)
        )
        r2 = run_scan(
            st, cfg, prof, symbols=["SPY", "AAPL"], now=datetime(2021, 4, 30, 23, 0, tzinfo=UTC)
        )
    assert not r2.baseline
    for a in r2.alerts:
        assert a["reason"] in {"action_change", "confidence_cross"}
    assert {c["symbol"] for c in r2.changes} <= {a["symbol"] for a in r2.alerts}
