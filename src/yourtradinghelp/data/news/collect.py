"""Collect, dedupe, score and store news; read the items an agent may see (spec 6.8.4, 9).

Visibility: an item is usable only from `available_from` (never before it was published or
fetched), the same rule bars follow (spec 6.1).
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from yourtradinghelp.data.news.base import Fetcher, NewsItem
from yourtradinghelp.data.news.dedupe import dedupe
from yourtradinghelp.data.news.finnhub import fetch_finnhub
from yourtradinghelp.data.news.gdelt import fetch_gdelt
from yourtradinghelp.data.news.rss import fetch_rss
from yourtradinghelp.data.news.synthetic import synthetic_news
from yourtradinghelp.data.sentiment.daily import daily_sentiment
from yourtradinghelp.data.sentiment.finbert import LexiconScorer, SentimentScorer
from yourtradinghelp.data.store import Store, naive_utc

log = logging.getLogger(__name__)
DEFAULT_WINDOW = {
    "equity": "7d",
    "etf_index": "7d",
    "fx": "48h",
    "crypto": "48h",
    "commodity": "7d",
}


def parse_window(w: str) -> timedelta:
    m = re.fullmatch(r"(\d+)([dh])", w.strip())
    if not m:
        raise ValueError(f"bad news window {w!r}; use e.g. 7d or 48h")
    n = int(m.group(1))
    return timedelta(days=n) if m.group(2) == "d" else timedelta(hours=n)


def save_news(store: Store, items: list[NewsItem]) -> int:
    for i in items:
        store.execute(
            """INSERT INTO news_items (item_id, tickers, published_at, available_from, publisher, title,
                 snippet, url, sentiment) VALUES (?,?,?,?,?,?,?,?,?)
               ON CONFLICT (item_id) DO UPDATE SET tickers=excluded.tickers, sentiment=excluded.sentiment,
                 available_from=least(news_items.available_from, excluded.available_from)""",
            [i.item_id, ",".join(i.tickers), naive_utc(i.published_at), naive_utc(i.available_from), i.publisher,
             i.title, i.snippet, i.url, i.sentiment],
        )  # fmt: skip
    return len(items)


def save_sentiment(store: Store, df: pd.DataFrame) -> None:
    for r in df.to_dict("records"):
        store.execute(
            """INSERT INTO sentiment_daily (symbol, "date", mean_score, count, ewm_7d) VALUES (?,?,?,?,?)
               ON CONFLICT (symbol, "date") DO UPDATE SET mean_score=excluded.mean_score,
                 count=excluded.count, ewm_7d=excluded.ewm_7d""",
            [r["symbol"], r["date"], float(r["mean_score"]), int(r["count"]), float(r["ewm_7d"])],
        )


def collect_news(
    store: Store,
    symbols: list[str],
    now: datetime,
    *,
    sources: list[str],
    fetcher: Fetcher | None = None,
    scorer: SentimentScorer | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, int]:
    """Fetch from each configured source (a failing source is logged and skipped), dedupe, score, store."""
    scorer = scorer or LexiconScorer()
    env = os.environ if env is None else env
    counts: dict[str, int] = {}
    for sym in symbols:
        items: list[NewsItem] = []
        for src in sources:
            try:
                if src == "synthetic":
                    items += synthetic_news(sym, now)
                elif fetcher is None:
                    raise RuntimeError(f"source {src!r} needs a fetcher")
                elif src == "rss":
                    items += fetch_rss(fetcher, sym, now)
                elif src == "gdelt":
                    items += fetch_gdelt(fetcher, sym, now)
                elif src == "finnhub":
                    items += fetch_finnhub(fetcher, sym, now, env.get("FINNHUB_API_KEY"))
                else:
                    raise ValueError(f"unknown news source {src!r}")
            except (OSError, RuntimeError, ValueError) as e:
                log.warning("news source %s failed for %s: %s", src, sym, e)
        items = dedupe(items)
        for it, s in zip(items, scorer.score([i.title for i in items]), strict=True):
            it.sentiment = s
        save_news(store, items)
        save_sentiment(store, daily_sentiment(items, sym))
        counts[sym] = len(items)
    return counts


def news_for(
    store: Store, symbol: str, now: datetime, window: timedelta, limit: int = 15
) -> list[dict[str, Any]]:
    """Newest-first items visible at `now` inside the window, at most `limit`."""
    df = store.query_df(
        """SELECT item_id, published_at, publisher, title, sentiment, url FROM news_items
           WHERE (',' || tickers || ',') LIKE ? AND available_from <= ? AND published_at >= ?
           ORDER BY published_at DESC, item_id LIMIT ?""",
        [f"%,{symbol},%", naive_utc(now), naive_utc(now - window), limit],
    )
    return [
        {"item_id": r["item_id"], "title": r["title"], "published": pd.Timestamp(r["published_at"]).strftime("%Y-%m-%d"),
         "published_ts": pd.Timestamp(r["published_at"]).tz_localize(UTC), "publisher": r["publisher"],
         "sentiment": 0.0 if pd.isna(r["sentiment"]) else round(float(r["sentiment"]), 2)}
        for r in df.to_dict("records")
    ]  # fmt: skip


def attach_moves(items: list[dict[str, Any]], bars: pd.DataFrame) -> list[dict[str, Any]]:
    """Price move since each item, from the first bar close at or after it to the last close."""
    if not items:
        return []
    out = []
    last = float(bars["close"].iloc[-1])
    closes = bars["close_ts"]
    for it in items:
        pos = int(closes.searchsorted(pd.Timestamp(it["published_ts"]), side="left"))
        move = 0.0 if pos >= len(bars) else 100.0 * (last / float(bars["close"].iloc[pos]) - 1.0)
        out.append(
            {k: v for k, v in it.items() if k != "published_ts"}
            | {"move_since_pct": round(move, 2)}
        )
    return out


def sentiment_summary(store: Store, symbol: str, now: datetime) -> dict[str, Any]:
    r = store.query_one(
        'SELECT ewm_7d, count FROM sentiment_daily WHERE symbol=? AND "date" <= ? ORDER BY "date" DESC LIMIT 1',
        [symbol, now.astimezone(UTC).date()],
    )
    return {} if r is None else {"ewm_7d": round(float(r[0]), 2)}
