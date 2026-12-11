"""Deduplicate news: same normalised headline, or a near-duplicate (token Jaccard >= 0.8)."""

from __future__ import annotations

import re

from yourtradinghelp.data.news.base import NewsItem

_WORD = re.compile(r"[a-z0-9]+")
STOP = {"the", "a", "an", "of", "to", "in", "on", "for", "and", "as", "at", "by", "is", "are"}


def tokens(title: str) -> frozenset[str]:
    return frozenset(w for w in _WORD.findall(title.lower()) if w not in STOP)


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return 0.0 if not a or not b else len(a & b) / len(a | b)


def dedupe(items: list[NewsItem], threshold: float = 0.8) -> list[NewsItem]:
    """Keep the earliest-published copy; merge tickers and sources of the copies dropped."""
    kept: list[tuple[NewsItem, frozenset[str]]] = []
    for it in sorted(items, key=lambda i: (i.published_at, i.item_id)):
        tk = tokens(it.title)
        for k, ktk in kept:
            if jaccard(tk, ktk) >= threshold:
                k.tickers = sorted(set(k.tickers) | set(it.tickers))
                k.sources = sorted(set(k.sources) | set(it.sources))
                break
        else:
            kept.append((it, tk))
    return [k for k, _ in kept]
