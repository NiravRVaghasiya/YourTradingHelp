"""Finnhub company news (optional key `FINNHUB_API_KEY`, read from the environment by the caller)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from urllib.parse import quote

from yourtradinghelp.data.news.base import Fetcher, NewsItem, make_item

URL = "https://finnhub.io/api/v1/company-news?symbol={s}&from={a}&to={b}&token={k}"


def parse_finnhub(text: str, symbol: str, fetched: datetime) -> list[NewsItem]:
    try:
        rows = json.loads(text)
    except ValueError:
        return []
    out: list[NewsItem] = []
    for r in rows if isinstance(rows, list) else []:
        try:
            pub = datetime.fromtimestamp(int(r["datetime"]), tz=UTC)
        except (KeyError, TypeError, ValueError, OSError):
            continue
        if r.get("headline"):
            out.append(
                make_item(
                    symbol,
                    pub,
                    fetched,
                    str(r.get("source", "finnhub")),
                    str(r["headline"]),
                    str(r.get("summary", "")),
                    str(r.get("url", "")),
                    "finnhub",
                )
            )
    return out


def fetch_finnhub(
    fetcher: Fetcher, symbol: str, fetched: datetime, key: str | None, days: int = 7
) -> list[NewsItem]:
    if not key:
        return []  # optional source: no key, no items
    b = fetched.astimezone(UTC).date()
    url = URL.format(s=quote(symbol), a=b - timedelta(days=days), b=b, k=quote(key))
    return parse_finnhub(fetcher.get(url), symbol, fetched)
