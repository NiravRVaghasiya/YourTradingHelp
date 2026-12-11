"""Deterministic synthetic headlines for the offline demo and tests (no network)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from yourtradinghelp.core.ids import stable_hash
from yourtradinghelp.data.news.base import NewsItem, make_item

POS = [
    "{s} beats earnings estimates and raises guidance",
    "Analysts upgrade {s} on strong demand",
    "{s} announces record buyback",
]
NEG = [
    "{s} cuts outlook after weak quarter",
    "Analysts downgrade {s} on margin concerns",
    "{s} faces regulatory probe and falls",
]
NEU = [
    "{s} schedules investor day",
    "{s} names new chief financial officer",
    "{s} to present at industry conference",
]


def synthetic_news(symbol: str, now: datetime, days: int = 5, per_day: int = 1) -> list[NewsItem]:
    out: list[NewsItem] = []
    now = now.astimezone(UTC)
    for d in range(days):
        day = (now - timedelta(days=d)).replace(hour=12, minute=0, second=0, microsecond=0)
        for k in range(per_day):
            h = int(stable_hash("synthnews", symbol, day.date(), k), 16)
            pool = (POS, NEG, NEU)[h % 3]
            title = pool[(h // 3) % len(pool)].format(s=symbol)
            pub = day - timedelta(hours=k)
            if pub <= now:
                out.append(
                    make_item(
                        symbol,
                        pub,
                        now,
                        "Synthetic Wire",
                        title,
                        "",
                        f"https://example.invalid/{symbol}/{d}/{k}",
                        "synthetic",
                    )
                )
    return out
