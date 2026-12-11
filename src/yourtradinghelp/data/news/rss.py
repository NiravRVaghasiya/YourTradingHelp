"""RSS news (default feed: Yahoo Finance headlines per symbol). Parsing is separate from fetching."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import quote

from yourtradinghelp.data.news.base import Fetcher, NewsItem, make_item

FEED = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}&region=US&lang=en-US"


def parse_rss(xml_text: str, symbol: str, fetched: datetime, source: str = "rss") -> list[NewsItem]:
    try:
        root = ET.fromstring(xml_text)  # noqa: S314 (feeds come from configured sources; no entities are expanded by expat defaults)
    except ET.ParseError:
        return []
    out: list[NewsItem] = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        when = it.findtext("pubDate")
        if not title or not when:
            continue
        try:
            pub = parsedate_to_datetime(when)
        except (TypeError, ValueError):
            continue
        if pub.tzinfo is None:
            pub = pub.replace(tzinfo=UTC)
        out.append(
            make_item(
                symbol,
                pub,
                fetched,
                (it.findtext("source") or source),
                title,
                it.findtext("description") or "",
                it.findtext("link") or "",
                source,
            )  # fmt: skip
        )
    return out


def fetch_rss(fetcher: Fetcher, symbol: str, fetched: datetime) -> list[NewsItem]:
    return parse_rss(fetcher.get(FEED.format(symbol=quote(symbol))), symbol, fetched)
