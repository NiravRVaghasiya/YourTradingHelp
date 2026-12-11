"""News item type and the injectable fetcher. Tests and the demo never touch the network."""

from __future__ import annotations

import re
import urllib.request
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html import unescape
from typing import Protocol

from yourtradinghelp.core.ids import stable_hash


@dataclass
class NewsItem:
    item_id: str
    tickers: list[str]
    published_at: datetime  # UTC
    available_from: datetime  # UTC: never earlier than publication or the time we fetched it
    publisher: str
    title: str
    snippet: str = ""
    url: str = ""
    sentiment: float | None = None
    sources: list[str] = field(default_factory=list)


class Fetcher(Protocol):
    def get(self, url: str) -> str: ...


class UrllibFetcher:
    def __init__(
        self, user_agent: str = "YourTradingHelp research tool", timeout: float = 20.0
    ) -> None:
        self.ua, self.timeout = user_agent, timeout

    def get(self, url: str) -> str:
        req = urllib.request.Request(url, headers={"User-Agent": self.ua})  # noqa: S310
        with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310
            return str(r.read().decode("utf-8", "replace"))


_TAGS = re.compile(r"<[^>]+>")


def clean_text(s: str, limit: int = 300) -> str:
    """Strip markup and control characters: text from the internet is data, rendered as plain text."""
    s = unescape(_TAGS.sub(" ", s or ""))
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()[:limit]


def make_item(
    symbol: str,
    published: datetime,
    fetched: datetime,
    publisher: str,
    title: str,
    snippet: str,
    url: str,
    source: str,
) -> NewsItem:
    pub = published.astimezone(UTC)
    title = clean_text(title, 200)
    return NewsItem(
        item_id="n" + stable_hash("news", title.lower(), pub.strftime("%Y-%m-%d"), length=10),
        tickers=[symbol], published_at=pub, available_from=max(pub, fetched.astimezone(UTC)),
        publisher=clean_text(publisher, 60), title=title, snippet=clean_text(snippet), url=url[:300], sources=[source],
    )  # fmt: skip
