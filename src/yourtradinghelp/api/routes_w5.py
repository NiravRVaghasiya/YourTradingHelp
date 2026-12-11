"""Week 5 routes: XTB trades for the chart overlay and the market context snapshot (spec 8.2).

`POST /import/xtb` takes the CSV as the request body (`Content-Type: text/csv`), not multipart:
multipart needs the `python-multipart` package, which is not a declared dependency (DEVIATIONS 88).
Imported trades are read back only by `GET /trades` for the chart. They are never put into an
agent's context.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request

from yourtradinghelp.data.context import market_snapshot
from yourtradinghelp.data.xtb_csv import XtbImportError, import_trades, parse_xtb_csv, read_trades

MAX_CSV_BYTES = 5_000_000


def register(app: FastAPI, p: str, auth: Callable[..., Any]) -> None:
    E = Depends(auth)

    @app.get(f"{p}/trades", tags=["trades"])
    def trades(symbol: str | None = None, eng: Any = E) -> dict[str, Any]:
        return {"trades": read_trades(eng.store, symbol)}

    @app.post(f"{p}/import/xtb", tags=["trades"])
    async def import_xtb(request: Request, eng: Any = E) -> dict[str, Any]:
        body = await request.body()
        if len(body) > MAX_CSV_BYTES:
            raise HTTPException(413, "file too large")
        try:
            text = body.decode("utf-8-sig")
        except UnicodeDecodeError as e:
            raise HTTPException(400, "the file must be UTF-8 text") from e
        xtb = eng.cfg.xtb or {}
        try:
            df = parse_xtb_csv(text, xtb.get("column_map"), xtb.get("symbol_map"))
        except XtbImportError as e:
            raise HTTPException(422, str(e)) from e
        added = import_trades(eng.store, df)
        return {"rows": len(df), "added": added, "symbols": sorted(set(df["symbol"]))}

    @app.get(f"{p}/context", tags=["data"])
    def context(eng: Any = E) -> dict[str, Any]:
        syms = eng.cfg.watchlist
        return market_snapshot(eng.store, datetime.now(UTC), syms)
