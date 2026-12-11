"""Market-pack data (spec 6.2.7 packs J-N): parsers for the free public formats, stored in
`corporate_events` and `context_series` with an honest `available_from`.

**Never called live from this build.** Every parser reads text or JSON that the caller already
holds (a file the user downloaded, or a test fixture written from the documented format), so the
exact column names and release times are assumptions to check against the real feeds:

* SEC EDGAR submissions JSON (`filings.recent`): 8-K with item 2.02 = earnings release, available at
  its acceptance time. Form 4 XML: non-derivative transactions with code `P` (open-market purchase).
* FINRA short interest (pipe-delimited): settlement date, short quantity, days to cover. Published
  about 8 days after settlement (assumption `SI_LAG_DAYS`), so it is never used before that.
* CFTC Commitments of Traders (legacy CSV): positions are as of Tuesday, released Friday 15:30 New
  York; available from the Saturday after (the "trading day after release" rule of strategy 33).
* ccxt `fetchFundingRateHistory` / `fetchOpenInterestHistory` rows (dicts with `timestamp`).
* EIA weekly stocks (API v2 JSON): the week ends Friday, released the next Wednesday (+5 days).
* FRED short-term interest rates, stored under `RATE:<CCY>` for the carry indicator.
"""

from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd

from yourtradinghelp.data.context import fetch_fred, parse_fred, store_series
from yourtradinghelp.data.store import Store

SI_LAG_DAYS = 8
COT_LAG_DAYS = 4  # Tuesday as-of date -> Saturday 00:00 UTC
EIA_LAG_DAYS = 5
# FRED ids of 3-month interbank / short-term rates by currency (monthly). Not verified live.
RATE_FRED = {
    "USD": "DTB3", "EUR": "IR3TIB01EZM156N", "GBP": "IR3TIB01GBM156N", "JPY": "IR3TIB01JPM156N",
    "CHF": "IR3TIB01CHM156N", "AUD": "IR3TIB01AUM156N", "CAD": "IR3TIB01CAM156N",
    "NZD": "IR3TIB01NZM156N",
}  # fmt: skip
# CFTC market name -> (symbol, sign). Futures on the foreign currency are long that currency, so a
# USD-base pair (USDJPY) flips the sign. Names are the legacy report's; check against the file.
COT_MARKETS = {
    "EURO FX - CHICAGO MERCANTILE EXCHANGE": ("EURUSD", 1.0),
    "BRITISH POUND - CHICAGO MERCANTILE EXCHANGE": ("GBPUSD", 1.0),
    "AUSTRALIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE": ("AUDUSD", 1.0),
    "NEW ZEALAND DOLLAR - CHICAGO MERCANTILE EXCHANGE": ("NZDUSD", 1.0),
    "JAPANESE YEN - CHICAGO MERCANTILE EXCHANGE": ("USDJPY", -1.0),
    "CANADIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE": ("USDCAD", -1.0),
    "SWISS FRANC - CHICAGO MERCANTILE EXCHANGE": ("USDCHF", -1.0),
    "GOLD - COMMODITY EXCHANGE INC.": ("GOLD", 1.0),
    "SILVER - COMMODITY EXCHANGE INC.": ("SILVER", 1.0),
    "COPPER- #1 - COMMODITY EXCHANGE INC.": ("COPPER", 1.0),
    "CRUDE OIL, LIGHT SWEET - NEW YORK MERCANTILE EXCHANGE": ("WTI", 1.0),
}  # fmt: skip


def _naive(ts: Any) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t


def store_events(
    store: Store, symbol: str, event_type: str, rows: Sequence[Mapping[str, Any]]
) -> int:
    """Upsert `corporate_events` rows: `ts`, `available_from` and an optional `value`."""
    n = 0
    for r in rows:
        store.execute(
            "INSERT OR REPLACE INTO corporate_events (symbol, event_type, event_ts, available_from,"
            " payload) VALUES (?, ?, ?, ?, ?)",
            [
                symbol,
                event_type,
                _naive(r["ts"]).to_pydatetime(),
                _naive(r["available_from"]).to_pydatetime(),
                json.dumps({"value": float(r.get("value", 1.0)), **r.get("extra", {})}),
            ],
        )
        n += 1
    return n


# ---- EDGAR -------------------------------------------------------------------------------------
def parse_edgar_earnings(text: str) -> list[dict[str, Any]]:
    """8-K filings with item 2.02 from a submissions JSON. The event is the acceptance time."""
    recent = json.loads(text).get("filings", {}).get("recent", {})
    rows = []
    forms, items, acc = (recent.get(k, []) for k in ("form", "items", "acceptanceDateTime"))
    for f, it, a in zip(forms, items, acc, strict=False):
        if f == "8-K" and "2.02" in str(it).split(",") and a:
            t = _naive(a)
            rows.append({"ts": t, "available_from": t, "value": 1.0})
    return rows


def parse_earnings_calendar(text: str) -> list[dict[str, Any]]:
    """Upcoming dates from a CSV `date,announced` (announced = when the date became known)."""
    df = pd.read_csv(io.StringIO(text))
    cols = {c.strip().lower(): c for c in df.columns}
    if "date" not in cols or "announced" not in cols:
        raise ValueError("earnings calendar CSV needs the columns 'date' and 'announced'")
    return [
        {"ts": _naive(d), "available_from": _naive(a), "value": 1.0}
        for d, a in zip(df[cols["date"]], df[cols["announced"]], strict=True)
    ]


def parse_form4_purchases(xml: str, accepted: Any) -> list[dict[str, Any]]:
    """Open-market purchases (code `P`) in a Form 4: value = shares x price in dollars."""
    root = ET.fromstring(xml)  # noqa: S314 - the file is the user's own download
    t = _naive(accepted)
    rows = []
    for tr in root.iter("nonDerivativeTransaction"):
        code = tr.findtext("transactionCoding/transactionCode")
        sh = tr.findtext("transactionAmounts/transactionShares/value")
        px = tr.findtext("transactionAmounts/transactionPricePerShare/value")
        if code == "P" and sh and px:
            rows.append({"ts": t, "available_from": t, "value": float(sh) * float(px)})
    return rows


# ---- FINRA, CFTC, EIA ------------------------------------------------------------------------
def parse_finra_short_interest(text: str) -> dict[str, pd.DataFrame]:
    """`{symbol: frame}` with `si` (shares short) and `dtc` (days to cover) per settlement date."""
    df = pd.read_csv(io.StringIO(text), sep="|")
    need = {"settlementDate", "symbolCode", "currentShortPositionQuantity", "daysToCoverQuantity"}
    if not need <= set(df.columns):
        raise ValueError(f"FINRA file needs the columns {sorted(need)}")
    out = {}
    for sym, g in df.groupby("symbolCode"):
        ts = pd.to_datetime(g["settlementDate"])
        out[str(sym)] = pd.DataFrame(
            {
                "ts": ts,
                "si": g["currentShortPositionQuantity"].astype(float),
                "dtc": g["daysToCoverQuantity"].astype(float),
                "published_at": ts,
                "available_from": ts + pd.Timedelta(days=SI_LAG_DAYS),
            }
        ).sort_values("ts")
    return out


def parse_cot(text: str, markets: Mapping[str, tuple[str, float]] = COT_MARKETS) -> dict[str, Any]:
    """Legacy CFTC CSV -> `{symbol: (commercial_net, noncommercial_net)}` frames (net long)."""
    df = pd.read_csv(io.StringIO(text))
    need = [
        "Market and Exchange Names", "As of Date in Form YYYY-MM-DD",
        "Commercial Positions-Long (All)", "Commercial Positions-Short (All)",
        "Noncommercial Positions-Long (All)", "Noncommercial Positions-Short (All)",
    ]  # fmt: skip
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"CFTC file lacks columns {miss}")
    out: dict[str, Any] = {}
    for name, g in df.groupby("Market and Exchange Names"):
        if name not in markets:
            continue
        sym, sign = markets[str(name)]
        ts = pd.to_datetime(g["As of Date in Form YYYY-MM-DD"])
        base = {
            "ts": ts,
            "published_at": ts,
            "available_from": ts + pd.Timedelta(days=COT_LAG_DAYS),
        }
        comm = sign * (g["Commercial Positions-Long (All)"] - g["Commercial Positions-Short (All)"])
        nonc = sign * (
            g["Noncommercial Positions-Long (All)"] - g["Noncommercial Positions-Short (All)"]
        )
        out[sym] = (
            pd.DataFrame({**base, "value": comm.astype(float)}).sort_values("ts"),
            pd.DataFrame({**base, "value": nonc.astype(float)}).sort_values("ts"),
        )
    return out


def parse_eia(text: str) -> pd.DataFrame:
    """EIA API v2 JSON (`response.data` with `period` and `value`), available 5 days after."""
    rows = json.loads(text).get("response", {}).get("data", [])
    ts = pd.to_datetime([r["period"] for r in rows])
    return pd.DataFrame(
        {
            "ts": ts,
            "value": [float(r["value"]) for r in rows],
            "published_at": ts,
            "available_from": ts + pd.Timedelta(days=EIA_LAG_DAYS),
        }
    ).sort_values("ts")


# ---- ccxt derivatives data -------------------------------------------------------------------
def parse_ccxt_rows(
    rows: Sequence[Mapping[str, Any]], key: str, *, lag_s: float = 0.0
) -> pd.DataFrame:
    """Rows of a ccxt history call (`timestamp` in ms) -> a context frame on `key`."""
    ts = pd.to_datetime([r["timestamp"] for r in rows], unit="ms")
    return pd.DataFrame(
        {
            "ts": ts,
            "value": [float(r[key]) for r in rows],
            "published_at": ts,
            "available_from": ts + pd.Timedelta(seconds=lag_s),
        }
    ).sort_values("ts")


# ---- storing -----------------------------------------------------------------------------------
def import_market_file(
    store: Store, kind: str, text: str, symbol: str | None = None, accepted: str | None = None
) -> int:
    """Store a downloaded file. `symbol` is needed for the kinds that do not name one."""

    def need() -> str:
        if not symbol:
            raise ValueError(f"{kind} needs --symbol")
        return symbol

    if kind == "earnings":
        return store_events(store, need(), "earnings", parse_edgar_earnings(text))
    if kind == "form4":
        if not accepted:
            raise ValueError("form4 needs --accepted (the filing's acceptance time, UTC)")
        return store_events(store, need(), "insider_buy", parse_form4_purchases(text, accepted))
    if kind == "earnings-calendar":
        return store_events(store, need(), "earnings", parse_earnings_calendar(text))
    if kind == "short-interest":
        n = 0
        for sym, f in parse_finra_short_interest(text).items():
            n += store_series(store, f"SI:{sym}", f.assign(value=f["si"]))
            n += store_series(store, f"DTC:{sym}", f.assign(value=f["dtc"]))
        return n
    if kind == "cot":
        n = 0
        for sym, (comm, nonc) in parse_cot(text).items():
            n += store_series(store, f"COT_COMM:{sym}", comm)
            n += store_series(store, f"COT_NONCOMM:{sym}", nonc)
        return n
    if kind == "eia":
        return store_series(store, "EIA_CRUDE", parse_eia(text))
    for k, key in (("funding", "fundingRate"), ("open-interest", "openInterestAmount")):
        if kind == k:
            rows = json.loads(text)
            sid = {"funding": "FUNDING", "open-interest": "OI"}[k]
            return store_series(store, f"{sid}:{need()}", parse_ccxt_rows(rows, key))
    if kind in ("basis", "long-short"):  # CSV-free JSON rows: {"timestamp", "value"}
        sid = {"basis": "FUT", "long-short": "LSR"}[kind]
        return store_series(store, f"{sid}:{need()}", parse_ccxt_rows(json.loads(text), "value"))
    if kind == "term":  # second-month price, JSON rows {"timestamp", "value"}
        return store_series(store, f"FRONT2:{need()}", parse_ccxt_rows(json.loads(text), "value"))
    raise ValueError(f"unknown context kind {kind!r}")


KINDS = (
    "earnings", "form4", "earnings-calendar", "short-interest", "cot", "eia", "funding", "open-interest",
    "basis", "long-short", "term",
)  # fmt: skip


def fetch_rates(
    store: Store,
    api_key: str | None,
    start: date,
    *,
    http_get: Callable[[str], str] | None = None,
    now: datetime | None = None,
    lag_days: int = 30,
) -> dict[str, int]:
    """FRED short-term rates stored as `RATE:<CCY>`. Monthly values are available `lag_days`
    after their date. Without a key nothing is fetched."""
    if not api_key:
        return {}
    import urllib.parse

    from yourtradinghelp.data.context import FRED_URL, _default_get

    get = http_get or _default_get
    now = now or datetime.now(UTC)
    out: dict[str, int] = {}
    for ccy, sid in RATE_FRED.items():
        url = FRED_URL.format(
            sid=urllib.parse.quote(sid), key=urllib.parse.quote(api_key), start=start.isoformat()
        )
        try:
            df = parse_fred(get(url), lag_days=lag_days, fetched_at=now)
        except Exception:  # a failed currency leaves its carry empty, nothing else
            out[ccy] = 0
            continue
        out[ccy] = store_series(store, f"RATE:{ccy}", df)
    return out


__all__ = [
    "KINDS", "RATE_FRED", "fetch_fred", "fetch_rates", "import_market_file",
    "parse_cot", "parse_edgar_earnings", "parse_eia", "parse_finra_short_interest",
    "parse_form4_purchases", "store_events",
]  # fmt: skip
