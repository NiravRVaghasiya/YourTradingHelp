"""A fake Alpaca PAPER trading server for tests (no sockets, no network).

It implements `HttpTransport`, so the adapter's real request code runs against it. Behaviour is
written from Alpaca's public documentation, not verified against the real service. Scripting:

* `fail_next("timeout_before")`  the next request raises a timeout without reaching the server
* `fail_next("timeout_after")`   the next request is applied, then times out (lost response)
* `fail_next("http:503")`        the next request answers that status
* `reject_next(code, message)`   the next POST /v2/orders answers that 4xx
* `market_open = True`           `opg` orders are then refused (422), as after the opening auction
* `fill(coid, qty, px)`          fill part or all of an order
"""

from __future__ import annotations

import itertools
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qs, urlsplit

from yourtradinghelp.paper.alpaca_paper import TransportTimeout


class FakeAlpaca:
    def __init__(self, equity: float = 100_000.0) -> None:
        self.cash = equity
        self.orders: dict[str, dict[str, Any]] = {}
        self.positions: dict[str, dict[str, float]] = {}
        self.marks: dict[str, float] = {}
        self.calls: list[tuple[str, str]] = []
        self.hosts: list[str] = []
        self._fail: list[tuple[str, tuple[str, str] | None]] = []
        self._reject: list[tuple[int, str]] = []
        self.market_open = False
        self.unreachable = False
        self._ids = itertools.count(1)

    # ---- scripting -------------------------------------------------------------------
    def fail_next(self, kind: str, times: int = 1, match: tuple[str, str] | None = None) -> None:
        """`match` = (method, path): only a request to that route consumes the failure."""
        self._fail += [(kind, match)] * times

    def reject_next(self, code: int, message: str) -> None:
        self._reject.append((code, message))

    def fill(self, coid: str, qty: float | None = None, px: float = 100.0) -> None:
        o = self.orders[coid]
        q = float(o["qty"]) - float(o["filled_qty"]) if qty is None else qty
        q = min(q, float(o["qty"]) - float(o["filled_qty"]))
        prev = float(o["filled_qty"])
        o["filled_qty"] = str(prev + q)
        o["filled_avg_price"] = str(px)
        full = prev + q >= float(o["qty"]) - 1e-9
        o["status"] = "filled" if full else "partially_filled"
        if full:
            o["filled_at"] = datetime.now(UTC).isoformat()
        signed = q if o["side"] == "buy" else -q
        p = self.positions.setdefault(o["symbol"], {"qty": 0.0, "avg": px})
        p["qty"] += signed
        self.cash -= signed * px
        self.marks[o["symbol"]] = px

    def equity(self) -> float:
        return self.cash + sum(
            p["qty"] * self.marks.get(s, p["avg"]) for s, p in self.positions.items()
        )

    # ---- HttpTransport -----------------------------------------------------------------
    def request(
        self, method: str, url: str, headers: dict[str, str], body: dict[str, Any] | None,
        timeout: float,
    ) -> tuple[int, Any]:  # fmt: skip
        u = urlsplit(url)
        self.hosts.append(u.netloc)
        self.calls.append((method, u.path + (f"?{u.query}" if u.query else "")))
        if self.unreachable:
            raise TransportTimeout("connection refused")
        if not headers.get("APCA-API-KEY-ID", "").startswith("PK"):
            return 401, {"message": "unauthorized"}
        fail = None
        for i, (kind, m) in enumerate(self._fail):
            if m is None or m == (method, u.path):
                fail = kind
                del self._fail[i]
                break
        if fail == "timeout_before":
            raise TransportTimeout("timed out")
        if fail and fail.startswith("http:"):
            return int(fail[5:]), {"message": "server error"}
        out = self._handle(method, u.path, parse_qs(u.query), body)
        if fail == "timeout_after":
            raise TransportTimeout("timed out after the server applied the request")
        return out

    def _handle(
        self, method: str, path: str, q: dict[str, list[str]], body: dict[str, Any] | None
    ) -> tuple[int, Any]:  # fmt: skip
        if path == "/v2/account" and method == "GET":
            return 200, {"equity": str(self.equity()), "cash": str(self.cash)}
        if path == "/v2/positions" and method == "GET":
            return 200, [
                {"symbol": s, "qty": str(p["qty"]), "avg_entry_price": str(p["avg"])}
                for s, p in self.positions.items() if abs(p["qty"]) > 1e-9
            ]  # fmt: skip
        if path == "/v2/positions" and method == "DELETE":
            res = []
            for s, p in list(self.positions.items()):
                if abs(p["qty"]) > 1e-9:
                    px = self.marks.get(s, p["avg"])
                    self.cash += p["qty"] * px
                    res.append({"symbol": s, "status": 200})
                    p["qty"] = 0.0
            return 207, res
        if path == "/v2/orders:by_client_order_id" and method == "GET":
            o = self.orders.get(q["client_order_id"][0])
            return (200, o) if o else (404, {"message": "order not found"})
        if path == "/v2/orders" and method == "GET":
            rows = list(self.orders.values())
            if q.get("status", ["all"])[0] == "open":
                rows = [o for o in rows if o["status"] in ("new", "accepted", "partially_filled")]
            return 200, rows
        if path == "/v2/orders" and method == "DELETE":
            res = []
            for o in self.orders.values():
                if o["status"] in ("new", "accepted", "partially_filled"):
                    o["status"] = "canceled"
                    res.append({"id": o["id"], "status": 200})
            return 207, res
        if path == "/v2/orders" and method == "POST":
            assert body is not None
            if self._reject:
                code, msg = self._reject.pop(0)
                return code, {"message": msg}
            coid = body["client_order_id"]
            if coid in self.orders:
                return 422, {"code": 40010001, "message": "client_order_id must be unique"}
            if self.market_open and body.get("time_in_force") == "opg":
                return 422, {"message": "unable to submit opg orders after the opening auction"}
            if float(body["qty"]) <= 0:
                return 422, {"message": "qty must be > 0"}
            o = {
                "id": f"A{next(self._ids):05d}", "client_order_id": coid, "symbol": body["symbol"],
                "side": body["side"], "qty": str(body["qty"]), "type": body["type"],
                "status": "accepted", "filled_qty": "0", "filled_avg_price": None,
                "submitted_at": datetime.now(UTC).isoformat(), "filled_at": None,
            }  # fmt: skip
            self.orders[coid] = o
            return 200, o
        return 404, {"message": f"no route {method} {path}"}
