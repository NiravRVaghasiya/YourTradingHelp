"""Alpaca market-data adapter (spec 6.1, optional): US stocks intraday history.

Reads bars from the data API (`data.alpaca.markets/v2/stocks/<symbol>/bars`) with the PAPER keys
`ALPACA_KEY_ID` and `ALPACA_SECRET`. It never touches a trading endpoint. The free plan serves
the IEX feed (a share of US volume): check the current limits and terms. Network access goes
through an injected `http_get(url, headers) -> dict`; the real API was never called from this
build, and the response layout (`bars[]` with `t o h l c v`, `next_page_token`) is from Alpaca's
public documentation.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any, ClassVar
from urllib.parse import urlencode

import pandas as pd

from yourtradinghelp.core.enums import AssetClass
from yourtradinghelp.data.base import RAW_COLUMNS, AdapterError, DataAdapter

BASE = "https://data.alpaca.markets/v2/stocks"
TF = {"1m": "1Min", "5m": "5Min", "15m": "15Min", "30m": "30Min", "1h": "1Hour", "1d": "1Day"}
MAX_PAGES = 100

HttpGet = Callable[[str, dict[str, str]], dict[str, Any]]


def _http_get(url: str, headers: dict[str, str]) -> dict[str, Any]:  # pragma: no cover - network
    import json
    import urllib.request

    req = urllib.request.Request(url, headers=headers)  # noqa: S310 - fixed https host
    try:
        with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310
            return dict(json.loads(r.read()))
    except OSError as e:
        raise AdapterError(f"alpaca: {e}") from e


class AlpacaAdapter(DataAdapter):
    name: ClassVar[str] = "alpaca"
    asset_classes: ClassVar[set[AssetClass]] = {"equity", "etf_index"}
    native_intervals: ClassVar[frozenset[str]] = frozenset(TF)

    def __init__(
        self, http_get: HttpGet | None = None, *, key_id: str | None = None,
        secret: str | None = None, feed: str = "iex",
    ) -> None:  # fmt: skip
        self._get = http_get or _http_get
        self._kid = key_id if key_id is not None else os.environ.get("ALPACA_KEY_ID", "")
        self._sec = secret if secret is not None else os.environ.get("ALPACA_SECRET", "")
        self.feed = feed

    def fetch(self, symbol: str, start: date, end: date, interval: str = "1d") -> pd.DataFrame:
        if interval not in TF:
            raise AdapterError(f"alpaca does not serve interval {interval!r}")
        if not (self._kid and self._sec):
            raise AdapterError("alpaca needs ALPACA_KEY_ID and ALPACA_SECRET (paper keys)")
        headers = {"APCA-API-KEY-ID": self._kid, "APCA-API-SECRET-KEY": self._sec}
        q: dict[str, str] = {
            "timeframe": TF[interval], "start": f"{start.isoformat()}T00:00:00Z",
            "end": f"{(end + timedelta(days=1)).isoformat()}T00:00:00Z", "limit": "10000",
            "adjustment": "raw", "feed": self.feed,
        }  # fmt: skip
        rows: list[dict[str, Any]] = []
        for _ in range(MAX_PAGES):
            body = self._get(f"{BASE}/{symbol}/bars?{urlencode(q)}", headers)
            rows += list(body.get("bars") or [])
            tok = body.get("next_page_token")
            if not tok:
                break
            q["page_token"] = str(tok)
        if not rows:
            return pd.DataFrame(columns=RAW_COLUMNS)
        d = pd.DataFrame(rows)
        ts = pd.to_datetime(d["t"], utc=True)
        if interval == "1d":
            ts = ts.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
        out = pd.DataFrame(
            {
                "ts": ts, "open": d["o"].astype(float), "high": d["h"].astype(float),
                "low": d["l"].astype(float), "close": d["c"].astype(float),
                "adj_close": float("nan"), "volume": d["v"].astype(float),
            }
        )  # fmt: skip
        return out[RAW_COLUMNS].reset_index(drop=True)
