"""Daily sentiment per symbol: mean score, count and a 7-day exponentially weighted mean."""

from __future__ import annotations

from datetime import date

import pandas as pd

from yourtradinghelp.data.news.base import NewsItem


def daily_sentiment(items: list[NewsItem], symbol: str) -> pd.DataFrame:
    rows = [
        (i.published_at.date(), float(i.sentiment))
        for i in items
        if symbol in i.tickers and i.sentiment is not None
    ]
    if not rows:
        return pd.DataFrame(columns=["symbol", "date", "mean_score", "count", "ewm_7d"])
    df = (
        pd.DataFrame(rows, columns=["date", "s"])
        .groupby("date")["s"]
        .agg(["mean", "count"])
        .sort_index()
    )
    df["ewm_7d"] = df["mean"].ewm(span=7, adjust=False).mean()  # uses only days up to each row
    out = df.reset_index().rename(columns={"mean": "mean_score"})
    out.insert(0, "symbol", symbol)
    out["count"] = out["count"].astype(int)
    out["date"] = out["date"].map(lambda d: date(d.year, d.month, d.day))
    return out[["symbol", "date", "mean_score", "count", "ewm_7d"]]
