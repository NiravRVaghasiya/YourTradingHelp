"""Market context: VIX, VIX3M, breadth and FRED series (spec 6.1, 6.2.2, 12 day 24).

Everything lands in `context_series(series_id, ts, value, published_at, available_from)` and is
read back by `available_from <= as_of`, so a scan or a backtest never sees a value before it was
published (no look-ahead). Network access is injected (`DataAdapter` for Yahoo, `http_get` for
FRED), so the tests run offline on fixtures written from the documented formats; the live
endpoints were never called from this build.

Breadth is computed from the bars YourTradingHelp holds for the given symbols (spec: "from your own
watchlist or universe"), so a short list gives a coarse reading.
"""

from __future__ import annotations

import json
import logging
import math
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd

from yourtradinghelp.data.base import AdapterError, DataAdapter
from yourtradinghelp.data.store import Store

log = logging.getLogger(__name__)
FRED_URL = "https://api.stlouisfed.org/fred/series/observations?series_id={sid}&api_key={key}&file_type=json&observation_start={start}"
VIX_SERIES = {"VIX": "^VIX", "VIX3M": "^VIX3M"}
VIX_TERM = {**VIX_SERIES, "VIX9D": "^VIX9D", "VIX6M": "^VIX6M"}  # pack N term structure (Week 7)
FRED_NAMES = {"T10Y2Y": "t10y2y", "BAMLH0A0HYM2": "credit_spread", "DTB3": "tbill_3m"}


def store_series(store: Store, series_id: str, df: pd.DataFrame) -> int:
    """Upsert rows `ts, value, published_at, available_from` (naive UTC timestamps)."""
    if df.empty:
        return 0
    d = df.assign(series_id=series_id)[
        ["series_id", "ts", "value", "published_at", "available_from"]
    ]
    store.con.register("ctx_in", d)
    try:
        store.con.execute(
            "INSERT OR REPLACE INTO context_series SELECT series_id, ts, value, published_at,"
            " available_from FROM ctx_in"
        )
    finally:
        store.con.unregister("ctx_in")
    return len(d)


def fetch_vix(
    store: Store,
    adapter: DataAdapter,
    start: date,
    end: date,
    *,
    now: datetime | None = None,
    series: dict[str, str] | None = None,
) -> dict[str, int]:
    """`^VIX` and `^VIX3M` closes (or `series`). A daily close is available from the next
    midnight UTC."""
    now = (now or datetime.now(UTC)).replace(tzinfo=None)
    out: dict[str, int] = {}
    for sid, symbol in (series or VIX_SERIES).items():
        try:
            raw = adapter.fetch(symbol, start, end)
        except AdapterError as e:
            log.warning("context %s not fetched: %s", sid, e)
            out[sid] = 0
            continue
        ts = pd.to_datetime(raw["ts"]).dt.tz_localize(None).dt.normalize()
        avail = pd.concat([ts + pd.Timedelta(days=1), pd.Series(now, index=ts.index)], axis=1).max(
            axis=1
        )
        frame = pd.DataFrame(
            {
                "ts": ts,
                "value": raw["close"].astype(float),
                "published_at": ts,
                "available_from": avail,
            }
        ).dropna(subset=["value"])
        out[sid] = store_series(store, sid, frame)
    return out


def parse_fred(text: str, *, lag_days: int, fetched_at: datetime) -> pd.DataFrame:
    """FRED `observations` JSON; '.' marks a missing value. `available_from` is the observation
    date plus `lag_days` (the release lag), never earlier than the first fetch."""
    obs = json.loads(text).get("observations", [])
    rows = []
    for o in obs:
        try:
            v = float(o["value"])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(v):
            continue
        ts = pd.Timestamp(o["date"])
        avail = max(ts + pd.Timedelta(days=lag_days), pd.Timestamp(fetched_at).tz_localize(None))
        rows.append({"ts": ts, "value": v, "published_at": ts, "available_from": avail})
    return pd.DataFrame(rows, columns=["ts", "value", "published_at", "available_from"])


def _default_get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "YourTradingHelp research tool"})
    with urllib.request.urlopen(req, timeout=20) as r:  # noqa: S310 - fixed https host
        return r.read().decode("utf-8")  # type: ignore[no-any-return]


def fetch_fred(
    store: Store,
    series: Sequence[str],
    api_key: str | None,
    start: date,
    *,
    lag_days: int = 1,
    http_get: Callable[[str], str] | None = None,
    now: datetime | None = None,
) -> dict[str, int]:
    """Without a key nothing is fetched and the fields stay empty (spec 9.1)."""
    if not api_key:
        return {}
    get = http_get or _default_get
    now = now or datetime.now(UTC)
    out: dict[str, int] = {}
    for sid in series:
        url = FRED_URL.format(
            sid=urllib.parse.quote(sid), key=urllib.parse.quote(api_key), start=start.isoformat()
        )
        try:
            df = parse_fred(get(url), lag_days=lag_days, fetched_at=now)
        except Exception as e:  # network or parse failure must not stop a scan
            log.warning("FRED %s not fetched: %s", sid, type(e).__name__)  # the URL holds the key
            out[sid] = 0
            continue
        out[sid] = store_series(store, sid, df)
    return out


def latest(store: Store, series_id: str, as_of: datetime) -> tuple[pd.Timestamp, float] | None:
    r = store.query_one(
        "SELECT ts, value FROM context_series WHERE series_id = ? AND available_from <= ?"
        " AND value IS NOT NULL ORDER BY ts DESC LIMIT 1",
        [series_id, as_of.replace(tzinfo=None)],
    )
    return None if r is None else (pd.Timestamp(r[0]), float(r[1]))


def breadth(
    store: Store, symbols: Sequence[str], as_of: datetime, *, timeframe: str = "1d"
) -> dict[str, float] | None:
    """Share of `symbols` closing above their SMA200 and the advance/decline split of the last
    bar, from the bars visible at `as_of`. None when fewer than 2 symbols have 200 bars."""
    above = adv = dec = n = 0
    for s in symbols:
        df = store.read_bars(
            s, timeframe, decision_time=as_of if as_of.tzinfo else as_of.replace(tzinfo=UTC)
        )
        if len(df) < 201:
            continue
        c = df["close"].astype(float)
        n += 1
        above += int(c.iloc[-1] > c.iloc[-200:].mean())
        adv += int(c.iloc[-1] > c.iloc[-2])
        dec += int(c.iloc[-1] < c.iloc[-2])
    if n < 2:
        return None
    return {
        "pct_above_sma200": round(100.0 * above / n, 0),
        "advancing": float(adv),
        "declining": float(dec),
        "symbols": float(n),
    }


def market_snapshot(store: Store, as_of: datetime, symbols: Sequence[str] = ()) -> dict[str, Any]:
    """What the Macro & Regime agent may quote: only values published by `as_of`. Fields with no
    data are absent, and `missing` names them, so nothing is invented."""
    vals: dict[str, Any] = {}
    for sid, name in (("VIX", "vix"), ("VIX3M", "vix3m"), *FRED_NAMES.items()):
        hit = latest(store, sid, as_of)
        if hit is not None:
            vals[name] = round(hit[1], 2)
    if "vix" in vals and vals.get("vix3m"):
        vals["vix_ratio"] = round(vals["vix"] / vals["vix3m"], 2)
    b = breadth(store, symbols, as_of) if symbols else None
    if b is not None:
        vals["breadth_pct_above_sma200"] = b["pct_above_sma200"]
        vals["advancing"], vals["declining"] = b["advancing"], b["declining"]
    missing = [
        label
        for key, label in (
            ("vix", "VIX"),
            ("vix3m", "VIX3M"),
            ("vix_ratio", "term structure"),
            ("t10y2y", "T10Y2Y"),
            ("credit_spread", "credit spread"),
            ("breadth_pct_above_sma200", "breadth"),
        )
        if key not in vals
    ]
    return {"values": vals, "missing": missing}
