"""GDELT DOC 2.0 article list (no key)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from urllib.parse import quote

from yourtradinghelp.data.news.base import Fetcher, NewsItem, make_item

URL = "https://api.gdeltproject.org/api/v2/doc/doc?query={q}&mode=artlist&format=json&maxrecords=50&sort=datedesc"


def parse_gdelt(text: str, symbol: str, fetched: datetime) -> list[NewsItem]:
    try:
        data = json.loads(text)
    except ValueError:
        return []
    out: list[NewsItem] = []
    for a in data.get("articles", []) if isinstance(data, dict) else []:
        try:
            pub = datetime.strptime(str(a["seendate"]), "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
        except (KeyError, ValueError):
            continue
        if not a.get("title"):
            continue
        out.append(
            make_item(
                symbol,
                pub,
                fetched,
                str(a.get("domain", "gdelt")),
                str(a["title"]),
                "",
                str(a.get("url", "")),
                "gdelt",
            )
        )
    return out


def fetch_gdelt(
    fetcher: Fetcher, symbol: str, fetched: datetime, query: str | None = None
) -> list[NewsItem]:
    return parse_gdelt(fetcher.get(URL.format(q=quote(query or symbol))), symbol, fetched)
