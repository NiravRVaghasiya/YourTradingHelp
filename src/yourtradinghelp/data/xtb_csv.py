"""Import your XTB trade history into `user_trades` (spec 6.1, 8.1, 8.2).

XTB export formats vary by platform and language, so columns map through
`config.xtb.column_map` (`{canonical: your column}`). The defaults below are the closed-position
columns of an English xStation export as I know them; the parser was tested on fixtures I wrote,
never on a real export. Check it against yours (`yth import-xtb FILE --dry-run`).

Each position becomes up to two rows: the open (side = the position's type) and, when a close
time and price are present, the close (the opposite side). Rows are de-duplicated on
`(symbol, ts, side, qty, price)`, so importing the same file twice changes nothing. Trades are
shown on the chart only. They are never sent to an agent or an LLM (spec 8.1, 6.8.6).
"""

from __future__ import annotations

import csv
import io
import json
import math
from typing import Any

import pandas as pd

from yourtradinghelp.data.store import Store

DEFAULT_MAP = {
    "symbol": "Symbol",
    "side": "Type",
    "qty": "Volume",
    "open_time": "Open time",
    "open_price": "Open price",
    "close_time": "Close time",
    "close_price": "Close price",
    "fees": "Commission",
}
TIME_FORMATS = ("%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S")
COLUMNS = ["symbol", "ts", "side", "qty", "price", "fees", "raw"]


class XtbImportError(ValueError):
    """The file does not look like the mapped export (names the missing columns)."""


def _num(s: Any) -> float:
    t = str(s).strip().replace("\u00a0", "").replace(" ", "")
    if not t:
        return math.nan
    if "," in t and "." not in t:
        t = t.replace(",", ".")
    else:
        t = t.replace(",", "")
    try:
        return float(t)
    except ValueError:
        return math.nan


def _time(s: Any) -> pd.Timestamp | None:
    t = str(s).strip()
    if not t:
        return None
    for f in TIME_FORMATS:
        try:
            return pd.to_datetime(t, format=f)
        except ValueError:
            continue
    return None


def parse_xtb_csv(
    text: str,
    column_map: dict[str, str] | None = None,
    symbol_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Parse an export into `symbol, ts, side, qty, price, fees, raw` (ts naive UTC)."""
    m = {**DEFAULT_MAP, **(column_map or {})}
    body = text.lstrip("\ufeff").strip()
    if not body:
        return pd.DataFrame(columns=COLUMNS)
    head = body.splitlines()[0]
    delim = ";" if head.count(";") > head.count(",") else ","
    rows = list(csv.DictReader(io.StringIO(body), delimiter=delim))
    have = set(rows[0].keys()) if rows else set(head.split(delim))
    need = [m[k] for k in ("symbol", "side", "qty", "open_time", "open_price")]
    missing = [c for c in need if c not in have]
    if missing:
        raise XtbImportError(
            f"columns {missing} not found; the file has {sorted(c for c in have if c)}. "
            "Set xtb.column_map in yourtradinghelp.yaml to map your export's names."
        )
    sym_map = symbol_map or {}
    out: list[dict[str, Any]] = []
    for r in rows:
        side = str(r[m["side"]]).strip().upper()
        if side not in ("BUY", "SELL"):
            continue  # balance, deposit and other non-trade rows
        sym = str(r[m["symbol"]]).strip()
        sym = sym_map.get(sym, sym)
        qty = _num(r[m["qty"]])
        fee = _num(r.get(m["fees"], "")) if m["fees"] in r else 0.0
        raw = json.dumps({k: v for k, v in r.items() if k}, sort_keys=True)
        t_open, p_open = _time(r[m["open_time"]]), _num(r[m["open_price"]])
        if t_open is not None and math.isfinite(p_open) and math.isfinite(qty):
            out.append(dict(symbol=sym, ts=t_open, side=side, qty=qty, price=p_open,
                            fees=0.0 if math.isnan(fee) else abs(fee), raw=raw))  # fmt: skip
        t_close = _time(r.get(m["close_time"], ""))
        p_close = _num(r.get(m["close_price"], ""))
        if t_close is not None and math.isfinite(p_close) and math.isfinite(qty):
            out.append(dict(symbol=sym, ts=t_close, side="SELL" if side == "BUY" else "BUY",
                            qty=qty, price=p_close, fees=0.0, raw=raw))  # fmt: skip
    return pd.DataFrame(out, columns=COLUMNS)


def import_trades(store: Store, df: pd.DataFrame) -> int:
    """Insert rows not already stored; returns the number added."""
    if df.empty:
        return 0
    have = store.query_df("SELECT symbol, ts, side, qty, price FROM user_trades")

    def keys(d: pd.DataFrame) -> list[tuple[Any, ...]]:
        return [
            (s, pd.Timestamp(t), sd, round(float(q), 8), round(float(p), 8))
            for s, t, sd, q, p in zip(
                d["symbol"], d["ts"], d["side"], d["qty"], d["price"], strict=True
            )
        ]

    stored = set(keys(have))
    new = df[[k not in stored for k in keys(df)]]
    new = new.drop_duplicates(["symbol", "ts", "side", "qty", "price"])
    if new.empty:
        return 0
    store.con.register("xtb_in", new[COLUMNS])
    try:
        store.con.execute(
            "INSERT INTO user_trades SELECT symbol, ts, side, qty, price, fees, raw FROM xtb_in"
        )
    finally:
        store.con.unregister("xtb_in")
    return len(new)


def read_trades(store: Store, symbol: str | None = None) -> list[dict[str, Any]]:
    sql = "SELECT symbol, ts, side, qty, price, fees FROM user_trades"
    df = store.query_df(
        sql + (" WHERE symbol = ?" if symbol else "") + " ORDER BY ts", [symbol] if symbol else None
    )
    return [
        {"symbol": r["symbol"], "ts": pd.Timestamp(r["ts"]).strftime("%Y-%m-%dT%H:%M:%SZ"), "side": r["side"],
         "qty": float(r["qty"]), "price": float(r["price"]), "fees": float(r["fees"])}
        for r in df.to_dict("records")
    ]  # fmt: skip
