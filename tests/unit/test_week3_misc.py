"""Alerts, news, auditor rules, scheduler and the Week 3 CLI."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from tests.unit.test_agents import make_signal
from yourtradinghelp.agents.audit import judge_checks
from yourtradinghelp.agents.llm.types import HttpResponse
from yourtradinghelp.alerts.dispatcher import (
    CaptureChannel,
    Dispatcher,
    EmailChannel,
    SlackChannel,
    TelegramChannel,
    build_channels,
    format_alert,
    plain,
)
from yourtradinghelp.cli import app as cli_app
from yourtradinghelp.core.config import load_config
from yourtradinghelp.core.ids import scan_id
from yourtradinghelp.data.news.base import clean_text
from yourtradinghelp.data.news.collect import attach_moves, collect_news, news_for, parse_window
from yourtradinghelp.data.news.dedupe import dedupe
from yourtradinghelp.data.news.finnhub import fetch_finnhub, parse_finnhub
from yourtradinghelp.data.news.gdelt import parse_gdelt
from yourtradinghelp.data.news.rss import parse_rss
from yourtradinghelp.data.news.synthetic import synthetic_news
from yourtradinghelp.data.sentiment.daily import daily_sentiment
from yourtradinghelp.data.sentiment.finbert import FinBertScorer, LexiconScorer
from yourtradinghelp.data.store import Store
from yourtradinghelp.profiles.loader import load_profiles
from yourtradinghelp.scheduler import Scheduler, due

ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2024, 3, 6, 23, 0, tzinfo=UTC)


# ---- alerts -----------------------------------------------------------------------------------
class Recorder:
    def __init__(self, status: int = 200) -> None:
        self.status, self.calls = status, []  # type: ignore[var-annotated]

    def post(
        self, url: str, headers: dict[str, str], body: dict[str, Any], timeout: float
    ) -> HttpResponse:
        self.calls.append((url, body))
        return HttpResponse(self.status)

    def get(self, url: str, headers: dict[str, str], timeout: float) -> HttpResponse:
        raise AssertionError


def test_alert_format_follows_the_spec() -> None:
    es = make_signal("BUY", 0.64)
    t = format_alert(es, {"headline": "NVDA: BUY signal, confidence 0.64"}, grounded=True)
    lines = t.splitlines()
    assert lines[0] == "[YourTradingHelp] NVDA → BUY (conf 0.64, regime TREND_UP)"
    assert lines[1].startswith("2/3 strategies agree · stop 95.00 · target 110.00 · size 9.5%")
    assert lines[2].startswith("Why: SMA20 100.50 above SMA50 97.20")
    assert (
        "Brief: NVDA: BUY signal, confidence 0.64 [grounded]" in t
        and lines[-1] == "Educational signal, not advice."
    )
    assert "not sized" in format_alert(make_signal("BUY", 0.64, plan=False))


def test_model_text_is_stripped_of_markup_in_alerts() -> None:
    assert (
        plain("<b>BUY</b> now `rm -rf` [x](http://e) *bold*\x07")
        == "BUY now rm -rf x(http://e) bold"
    )
    t = format_alert(make_signal(), {"headline": "<script>alert(1)</script>**Strong** buy"})
    assert "<" not in t.split("Brief:")[1] and "*" not in t


def test_channels_dedupe_and_isolate_failures(tmp_path: Path) -> None:
    ok, bad = CaptureChannel("ok"), CaptureChannel("bad")
    bad.send = lambda text: (_ for _ in ()).throw(RuntimeError("down"))  # type: ignore[method-assign]
    events: list[Any] = []
    with Store.open(tmp_path) as st:
        d = Dispatcher(st, [bad, ok], lambda t, p: events.append((t, p)))
        es = make_signal()
        first = d.dispatch(es, {"headline": "h"})
        assert first == [
            {"channel": "bad", "status": "failed"},
            {"channel": "ok", "status": "sent"},
        ]
        again = d.dispatch(es, {"headline": "h"})  # the failed one retries, the sent one is deduped
        assert again == [
            {"channel": "bad", "status": "failed"},
            {"channel": "ok", "status": "duplicate"},
        ]
        assert len(ok.messages) == 1 and [e[0] for e in events] == ["alert.sent"]
        other = make_signal("SELL")  # a different action on the same bar is a different alert
        assert d.dispatch(other)[1]["status"] == "sent"


def test_telegram_slack_email_payloads_and_secret_handling() -> None:
    rec = Recorder()
    TelegramChannel(rec, "TOKEN123", "42").send("hi")  # type: ignore[arg-type]
    SlackChannel(rec, "https://hooks.example/x").send("a < b & c")  # type: ignore[arg-type]
    assert (
        rec.calls[0][0] == "https://api.telegram.org/botTOKEN123/sendMessage"
        and rec.calls[0][1]["chat_id"] == "42"
    )
    assert rec.calls[1][1]["text"] == "a &lt; b &amp; c"
    with pytest.raises(RuntimeError) as ei:
        TelegramChannel(Recorder(500), "TOKEN123", "42").send("x")  # type: ignore[arg-type]
    assert "TOKEN123" not in str(ei.value)
    sent: list[Any] = []

    class FakeSMTP:
        def __init__(self, host: str, port: int, timeout: int) -> None:
            sent.append(("connect", host, port))

        def __enter__(self) -> FakeSMTP:
            return self

        def __exit__(self, *a: Any) -> None:
            return None

        def starttls(self) -> None:
            sent.append("tls")

        def login(self, u: str, p: str) -> None:
            sent.append(("login", u))

        def send_message(self, m: Any) -> None:
            sent.append(("msg", m["To"], m["Subject"], m.get_content_type()))

    EmailChannel("smtp.test", 587, "u", "pw", "me@x.test", FakeSMTP).send(
        "[YourTradingHelp] NVDA → BUY\nbody"
    )
    assert sent == [
        ("connect", "smtp.test", 587),
        "tls",
        ("login", "u"),
        ("msg", "me@x.test", "[YourTradingHelp] NVDA → BUY", "text/plain"),
    ]


def test_build_channels_reads_secrets_from_the_environment_only() -> None:
    cfg = {"telegram": {"enabled": True}, "slack": {"enabled": True}, "email": {"enabled": False}}
    chans, notes = build_channels(
        cfg, {"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "1"}, Recorder()
    )  # type: ignore[arg-type]
    assert [c.name for c in chans] == ["telegram"] and any("SLACK_WEBHOOK_URL" in n for n in notes)
    assert build_channels({"telegram": {"enabled": False}}, {}, Recorder())[0] == []  # type: ignore[arg-type]


# ---- news -------------------------------------------------------------------------------------------
RSS = """<rss><channel><item><title><![CDATA[NVDA beats <b>estimates</b>]]></title><pubDate>Tue, 05 Mar 2024 14:00:00 GMT</pubDate>
<link>https://x.test/1</link><description>Strong quarter</description></item>
<item><title>Bad date</title><pubDate>nonsense</pubDate></item></channel></rss>"""


def test_parsers_clean_text_and_stamp_availability() -> None:
    fetched = datetime(2024, 3, 5, 20, tzinfo=UTC)
    (it,) = parse_rss(RSS, "NVDA", fetched)
    assert it.title == "NVDA beats estimates" and it.published_at == datetime(
        2024, 3, 5, 14, tzinfo=UTC
    )
    assert it.available_from == fetched  # never before it was fetched
    gd = parse_gdelt(
        json.dumps(
            {
                "articles": [
                    {
                        "title": "Probe into NVDA",
                        "seendate": "20240305T101500Z",
                        "url": "u",
                        "domain": "d.test",
                    },
                    {"title": "x"},
                ]
            }
        ),
        "NVDA",
        fetched,
    )
    assert len(gd) == 1 and gd[0].published_at.hour == 10
    fh = parse_finnhub(
        json.dumps(
            [
                {
                    "headline": "NVDA record",
                    "datetime": 1709640000,
                    "source": "s",
                    "summary": "<i>ok</i>",
                }
            ]
        ),
        "NVDA",
        fetched,
    )
    assert fh[0].snippet == "ok"
    assert parse_rss("<<not xml", "X", fetched) == [] and parse_gdelt("nope", "X", fetched) == []
    assert fetch_finnhub(None, "NVDA", fetched, None) == []  # type: ignore[arg-type]  # no key, no call
    assert clean_text("a\x00b <i>c</i>") == "a b c"


def test_dedupe_keeps_the_earliest_and_merges_tickers() -> None:
    a = synthetic_news("NVDA", NOW, days=1)[0]
    b = synthetic_news("AAPL", NOW, days=1)[0]
    b.title = a.title + " today"
    b.published_at = a.published_at + timedelta(hours=1)
    c = synthetic_news("NVDA", NOW, days=2)[1]
    out = dedupe([b, a, c])
    merged = next(o for o in out if o.title == a.title)
    assert (
        len(out) == 2
        and merged.tickers == ["AAPL", "NVDA"]
        and merged.published_at == a.published_at
    )


def test_lexicon_sentiment_and_daily_aggregate() -> None:
    s = LexiconScorer().score(
        [
            "Company beats estimates and raises guidance",
            "Analysts downgrade stock on margin concerns",
            "Board meets on Tuesday",
        ]
    )
    assert s[0] > 0.3 and s[1] < -0.3 and s[2] == 0.0
    items = synthetic_news("NVDA", NOW, days=6)
    for i, sc in zip(items, LexiconScorer().score([i.title for i in items]), strict=True):
        i.sentiment = sc
    df = daily_sentiment(items, "NVDA")
    assert len(df) == 6 and df["count"].sum() == 6 and df["ewm_7d"].notna().all()
    with pytest.raises(RuntimeError, match="transformers"):
        FinBertScorer()  # the optional extra is not installed in this build


def test_news_visibility_window_and_move(tmp_path: Path) -> None:
    with Store.open(tmp_path) as st:
        collect_news(st, ["NVDA"], NOW, sources=["synthetic"])
        got = news_for(st, "NVDA", NOW, parse_window("7d"))
        assert 1 <= len(got) <= 5 and all(g["item_id"].startswith("n") for g in got)
        assert (
            news_for(st, "NVDA", NOW - timedelta(days=30), parse_window("7d")) == []
        )  # not yet published or fetched
        assert news_for(st, "AAPL", NOW, parse_window("7d")) == []
        assert len(news_for(st, "NVDA", NOW, parse_window("48h"))) <= len(got)
    with pytest.raises(ValueError):
        parse_window("a week")


def test_unreachable_news_source_is_skipped_not_fatal(tmp_path: Path) -> None:
    class Down:
        def get(self, url: str) -> str:
            raise OSError("no network")

    with Store.open(tmp_path) as st:
        assert (
            collect_news(st, ["NVDA"], NOW, sources=["rss", "synthetic"], fetcher=Down())["NVDA"]
            > 0
        )  # type: ignore[arg-type]
    assert attach_moves([], None) == []  # type: ignore[arg-type]


# ---- auditor rules --------------------------------------------------------------------------------------
BASE = dict(
    oos_trades=60,
    oos_sharpe=1.0,
    line=0.6,
    trials=11,
    sharpe_2x=0.7,
    recent=0.9,
    full=1.0,
    regime_share=55.0,
)


@pytest.mark.parametrize(
    ("over", "check"),
    [({"oos_trades": 29}, "trade_count"), ({"oos_sharpe": 0.5}, "multiple_testing"), ({"sharpe_2x": 0.0}, "cost_fragility"),
     ({"recent": -0.1, "full": 0.6}, "recency"), ({"regime_share": 81.0}, "regime_dependence")],
)  # fmt: skip
def test_each_check_makes_trust_low_at_its_threshold(over: dict[str, Any], check: str) -> None:
    checks, reasons, trust = judge_checks(**{**BASE, **over})
    assert checks[check] == "fail" and trust == "low" and reasons


def test_boundaries_and_not_computed() -> None:
    assert judge_checks(**{**BASE, "oos_trades": 30})[2] == "high"
    assert (
        judge_checks(**{**BASE, "recent": -0.1, "full": 0.5})[0]["recency"] == "pass"
    )  # full period must be above 0.5
    checks, _, trust = judge_checks(
        **{**BASE, "line": None, "sharpe_2x": None, "recent": None, "regime_share": None}
    )
    assert (
        checks["multiple_testing"] == checks["cost_fragility"] == "not computed"
        and trust == "medium"
    )
    assert (
        judge_checks(
            oos_trades=None,
            oos_sharpe=None,
            line=None,
            trials=0,
            sharpe_2x=None,
            recent=None,
            full=None,
            regime_share=None,
        )[2]
        == "low"
    )


# ---- scheduler -----------------------------------------------------------------------------------------------
def test_due_catches_up_once_and_never_repeats(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "config" / "yourtradinghelp.yaml")
    prof = load_profiles(ROOT / "config" / "profiles.yaml")["swing_equity"]
    with Store.open(tmp_path) as st:
        close = due(prof, cfg, datetime(2024, 3, 6, 21, 40, tzinfo=UTC), st)
        assert close == datetime(2024, 3, 6, 21, 0, tzinfo=UTC)
        before = due(
            prof, cfg, datetime(2024, 3, 6, 21, 10, tzinfo=UTC), st
        )  # 21:10 < close + 30 min
        assert before == datetime(
            2024, 3, 5, 21, 0, tzinfo=UTC
        )  # the previous bar was never scanned: catch up
        ran: list[Any] = []
        s = Scheduler(st, cfg, {prof.id: prof}, lambda p, c: ran.append((p.id, c)))
        cfg.profiles.active[:] = [prof.id]
        assert (
            s.tick(datetime(2024, 3, 6, 21, 40, tzinfo=UTC)) == [(prof.id, close)]
            and s.tick(datetime(2024, 3, 6, 21, 41, tzinfo=UTC)) == []
        )
        st.upsert_scan(scan_id(prof.id, close), prof.id, close, status="done")
        assert due(prof, cfg, datetime(2024, 3, 6, 22, 0, tzinfo=UTC), st) is None
        assert due(prof, cfg, datetime(2024, 3, 9, 12, 0, tzinfo=UTC), st) == datetime(
            2024, 3, 8, 21, 0, tzinfo=UTC
        )  # weekend: Friday's bar
        s.tick(datetime(2024, 3, 9, 12, 0, tzinfo=UTC))
        assert len(s._started) == 2  # Wednesday's and Friday's bars
        s.tick(datetime(2024, 3, 30, 12, 0, tzinfo=UTC))  # weeks later: old ids are dropped
        assert scan_id(prof.id, close) not in s._started


def test_a_failing_profile_does_not_stop_the_tick(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "config" / "yourtradinghelp.yaml")
    profs = load_profiles(ROOT / "config" / "profiles.yaml")
    calls: list[str] = []

    def run(p: Any, c: datetime) -> None:
        calls.append(p.id)
        if p.id == "swing_equity":
            raise RuntimeError("boom")

    with Store.open(tmp_path) as st:
        s = Scheduler(st, cfg, profs, run)
        fired = s.tick(datetime(2024, 3, 6, 21, 40, tzinfo=UTC))
        assert [f[0] for f in fired] == ["position_etf"] and set(calls) == {
            "swing_equity",
            "position_etf",
        }
        s.tick(datetime(2024, 3, 6, 21, 41, tzinfo=UTC))
        assert calls.count("swing_equity") == 2  # the failed one retries on the next tick


# ---- CLI ------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cli_project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("cliw3")
    shutil.copytree(ROOT / "config", root / "config")
    cf = root / "config" / "yourtradinghelp.yaml"
    cf.write_text(
        cf.read_text(encoding="utf-8")
        .replace("primary: yahoo", "primary: synthetic")
        .replace("fallback: stooq", "fallback: null"),
        encoding="utf-8",
    )
    r = CliRunner()
    assert r.invoke(cli_app, ["init", "--config", str(cf)]).exit_code == 0
    assert (
        r.invoke(
            cli_app,
            ["fetch", "--symbols", "SPY,AAPL", "--source", "synthetic", "--config", str(cf)],
        ).exit_code
        == 0
    )
    return root


def test_cli_scan_explain_explain_and_llm_commands(cli_project: Path) -> None:
    cf = str(cli_project / "config" / "yourtradinghelp.yaml")
    r = CliRunner()
    out = r.invoke(
        cli_app,
        ["scan", "--profile", "swing_equity", "--symbols", "SPY,AAPL", "--explain", "--config", cf],
    )
    assert out.exit_code == 0, out.output
    assert "brief SPY:" in out.output and "grounded" in out.output and "demo" in out.output
    ex = r.invoke(cli_app, ["explain", "SPY", "--config", cf])
    assert (
        ex.exit_code == 0
        and "Educational signal, not advice." in ex.output
        and "grounded: True" in ex.output
    )
    assert (
        r.invoke(cli_app, ["explain", "SPY", "--agents", "wizard", "--config", cf]).exit_code == 2
    )
    assert r.invoke(cli_app, ["explain", "ZZZ", "--config", cf]).exit_code == 1
    al = r.invoke(cli_app, ["agents", "list", "--config", cf])
    assert "analyst" in al.output and "Weeks 6-7" not in al.output  # specialists built (Week 7)
    assert "stocks        alias=fast    prompt=v1" in al.output
    assert (
        "ollama"
        in r.invoke(cli_app, ["llm", "presets", "--search", "local", "--config", cf]).output
    )
    rt = r.invoke(cli_app, ["llm", "route", "--config", cf])
    assert (
        rt.exit_code == 0 and "template" in rt.output and "model not set (placeholder)" in rt.output
    )
    us = r.invoke(cli_app, ["llm", "usage", "--config", cf])
    assert us.exit_code == 0 and "month spend" in us.output
    news = r.invoke(
        cli_app, ["fetch-news", "--symbols", "SPY", "--source", "synthetic", "--config", cf]
    )
    assert news.exit_code == 0 and "SPY:" in news.output
    assert r.invoke(cli_app, ["llm", "test", "nope", "--model", "x", "--config", cf]).exit_code == 2
