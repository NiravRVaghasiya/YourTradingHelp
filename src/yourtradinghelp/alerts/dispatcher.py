"""Alert dispatcher (spec 6.7): format, send to each enabled channel, dedupe on
(symbol, ts, action, channel) through `alerts_log`.

Everything sent is plain text: brief fields written by a model are stripped of markup and control
characters first, and no brief field feeds the alert's action, stop, target or size (those come
from the ensemble signal and its position plan). Secrets come from the environment, never from
YAML, and never appear in a log line.
"""

from __future__ import annotations

import logging
import re
import smtplib
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from email.message import EmailMessage
from typing import Any, Protocol

from yourtradinghelp.agents.llm.types import Transport
from yourtradinghelp.core.schemas import EnsembleSignal
from yourtradinghelp.data.store import Store, naive_utc

log = logging.getLogger(__name__)
DISCLAIMER = "Educational signal, not advice."
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_MARKUP = re.compile(r"<[^>]*>|[`*~\[\]]+")


def plain(s: str, limit: int = 300) -> str:
    s = _CTRL.sub(" ", _MARKUP.sub("", s))
    return re.sub(r"[ \t]+", " ", s).strip()[:limit]


def format_alert(
    es: EnsembleSignal,
    brief: Mapping[str, Any] | None = None,
    *,
    grounded: bool | None = None,
    budget_limited: bool = False,
) -> str:
    """The alert text of spec 6.7, plus the brief headline when there is one."""
    agree = [v for v in es.votes if v.action == es.action]
    head = f"[YourTradingHelp] {es.symbol} → {es.action} (conf {es.confidence:.2f}, regime {es.regime})"
    parts = [f"{len(agree)}/{len(es.votes)} strategies agree"]
    if es.sizing is not None:
        parts += [
            f"stop {es.sizing.stop:.2f}",
            f"target {es.sizing.target:.2f}",
            f"size {100 * es.sizing.size_pct_equity:.1f}%",
        ]
    else:
        parts.append("not sized")
    top = sorted(agree, key=lambda v: -es.weights.get(v.strategy_key, 0.0))[:3]
    lines = [head, " · ".join(parts)]
    if top:
        lines.append("Why: " + ", ".join(plain(v.reason, 110) for v in top))
    if brief is not None:
        tag = (
            ""
            if grounded is None
            else (" [grounded]" if grounded else " [template section, not fully grounded]")
        )
        if budget_limited:
            tag += " [template brief: budget limit]"
        lines.append(f"Brief: {plain(str(brief.get('headline', '')), 160)}{tag}")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


class Channel(Protocol):
    name: str

    def send(self, text: str) -> None: ...


class TelegramChannel:
    name = "telegram"

    def __init__(
        self, transport: Transport, token: str, chat_id: str, timeout: float = 15.0
    ) -> None:
        self.t, self._token, self.chat_id, self.timeout = transport, token, chat_id, timeout

    def send(self, text: str) -> None:
        url = f"https://api.telegram.org/bot{self._token}/sendMessage"
        resp = self.t.post(
            url,
            {},
            {"chat_id": self.chat_id, "text": text, "disable_web_page_preview": True},
            self.timeout,
        )
        if resp.status != 200:
            raise RuntimeError(
                f"telegram answered HTTP {resp.status}"
            )  # the URL (token) is not logged


class SlackChannel:
    name = "slack"

    def __init__(self, transport: Transport, webhook: str, timeout: float = 15.0) -> None:
        self.t, self._hook, self.timeout = transport, webhook, timeout

    def send(self, text: str) -> None:
        safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        resp = self.t.post(self._hook, {}, {"text": safe}, self.timeout)
        if resp.status != 200:
            raise RuntimeError(f"slack answered HTTP {resp.status}")


class EmailChannel:
    name = "email"

    def __init__(
        self,
        host: str,
        port: int,
        user: str | None,
        password: str | None,
        to: str,
        smtp_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.host, self.port, self.user, self._pw, self.to = host, port, user, password, to
        self.factory = smtp_factory or smtplib.SMTP

    def send(self, text: str) -> None:
        msg = EmailMessage()
        msg["Subject"] = text.splitlines()[0][:120]
        msg["From"] = self.user or "yourtradinghelp@localhost"
        msg["To"] = self.to
        msg.set_content(text)  # text/plain only
        with self.factory(self.host, self.port, timeout=20) as s:
            if self.user and self._pw:
                s.starttls()
                s.login(self.user, self._pw)
            s.send_message(msg)


class CaptureChannel:
    """Keeps messages in memory: the offline demo and the tests."""

    def __init__(self, name: str = "capture") -> None:
        self.name, self.messages = name, []  # type: ignore[var-annotated]

    def send(self, text: str) -> None:
        self.messages.append(text)


def build_channels(
    alerts_cfg: Mapping[str, Any],
    env: Mapping[str, str],
    transport: Transport,
    smtp_factory: Callable[..., Any] | None = None,
) -> tuple[list[Channel], list[str]]:
    """Enabled channels with their secrets from `env`; a channel missing a secret is reported, not built."""
    chans: list[Channel] = []
    notes: list[str] = []

    def on(name: str) -> bool:
        return bool((alerts_cfg.get(name) or {}).get("enabled"))

    if on("telegram"):
        tok, chat = env.get("TELEGRAM_BOT_TOKEN"), env.get("TELEGRAM_CHAT_ID")
        if tok and chat:
            chans.append(TelegramChannel(transport, tok, chat))
        else:
            notes.append(
                "telegram is enabled but TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is not set"
            )
    if on("slack"):
        hook = env.get("SLACK_WEBHOOK_URL")
        if hook:
            chans.append(SlackChannel(transport, hook))
        else:
            notes.append("slack is enabled but SLACK_WEBHOOK_URL is not set")
    if on("email"):
        host, to = env.get("SMTP_HOST"), env.get("ALERT_EMAIL_TO")
        if host and to:
            chans.append(
                EmailChannel(
                    host,
                    int(env.get("SMTP_PORT", "587")),
                    env.get("SMTP_USER"),
                    env.get("SMTP_PASSWORD"),
                    to,
                    smtp_factory,
                )
            )
        else:
            notes.append("email is enabled but SMTP_HOST or ALERT_EMAIL_TO is not set")
    return chans, notes


class Dispatcher:
    def __init__(
        self,
        store: Store,
        channels: list[Channel],
        emit: Callable[[str, dict[str, Any]], object] | None = None,
    ) -> None:
        self.store, self.channels = store, channels
        self.emit = emit or (lambda *_: None)

    def already_sent(self, symbol: str, ts: datetime, action: str, channel: str) -> bool:
        r = self.store.query_one(
            "SELECT status FROM alerts_log WHERE symbol=? AND ts=? AND action=? AND channel=?",
            [symbol, naive_utc(ts), action, channel],
        )
        return r is not None and r[0] == "sent"

    def dispatch(
        self,
        es: EnsembleSignal,
        brief: Mapping[str, Any] | None = None,
        *,
        grounded: bool | None = None,
        budget_limited: bool = False,
    ) -> list[dict[str, str]]:
        text = format_alert(es, brief, grounded=grounded, budget_limited=budget_limited)
        out: list[dict[str, str]] = []
        for ch in self.channels:
            if self.already_sent(es.symbol, es.ts, es.action, ch.name):
                out.append({"channel": ch.name, "status": "duplicate"})
                continue
            try:
                ch.send(text)
                status = "sent"
            except Exception as e:  # a broken channel must not stop the others
                log.warning("alert channel %s failed: %s", ch.name, type(e).__name__)
                status = "failed"
            self.store.execute(
                """INSERT INTO alerts_log (symbol, ts, action, channel, sent_at, status) VALUES (?,?,?,?,?,?)
                   ON CONFLICT (symbol, ts, action, channel) DO UPDATE SET sent_at=excluded.sent_at, status=excluded.status""",
                [
                    es.symbol,
                    naive_utc(es.ts),
                    es.action,
                    ch.name,
                    naive_utc(datetime.now(UTC)),
                    status,
                ],
            )
            out.append({"channel": ch.name, "status": status})
            if status == "sent":
                self.emit(
                    "alert.sent", {"channel": ch.name, "symbol": es.symbol, "action": es.action}
                )
        return out
