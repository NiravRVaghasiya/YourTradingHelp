"""Alpaca PAPER adapter (spec 6.10). Paper endpoints only; there is no live code path.

Every request goes through an injected `HttpTransport`; tests use a fake Alpaca server and the
real transport (`UrllibTransport`) was never run against the network in this build. Endpoint
and field names follow Alpaca's public Trading API documentation (v2): `POST /v2/orders`,
`GET /v2/orders:by_client_order_id`, `GET /v2/orders`, `DELETE /v2/orders`, `GET /v2/positions`,
`DELETE /v2/positions`, `GET /v2/account`. Not verified against the live paper service.

Failure classes (spec 6.10):
* timeout, connection error, HTTP 429 and 5xx are retried with backoff; when the retries are
  used up the operation raises `BrokerError`, which counts towards `max_broker_errors`;
* 422 on a new order whose message says the client order id is taken -> `DuplicateClientOrderId`
  (success, never a broker error); any other 4xx on an order -> `OrderRejected` (one order
  refused, not a broker error); 401 and 403 on anything else -> `BrokerError` (the keys do not work).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Protocol
from urllib.parse import urlencode, urlsplit

from yourtradinghelp.paper.guard import (
    PAPER_BASE,
    PAPER_HOST,
    validate_paper_key,
    validate_paper_url,
)
from yourtradinghelp.paper.types import (
    Account,
    BrokerError,
    BrokerOrder,
    BrokerPosition,
    DuplicateClientOrderId,
    OrderRejected,
    OrderRequest,
    PaperGuardError,
)


class TransportTimeout(Exception):
    """The request timed out or the connection failed (the order may or may not have arrived)."""


class HttpTransport(Protocol):
    def request(
        self, method: str, url: str, headers: dict[str, str], body: dict[str, Any] | None,
        timeout: float,
    ) -> tuple[int, Any]: ...  # fmt: skip


class UrllibTransport:  # pragma: no cover - the only place that could open a socket
    """Real HTTP. It re-checks the host on every request, so it cannot reach a live endpoint."""

    def request(
        self, method: str, url: str, headers: dict[str, str], body: dict[str, Any] | None,
        timeout: float,
    ) -> tuple[int, Any]:  # fmt: skip
        import urllib.error
        import urllib.request

        u = urlsplit(url)
        if u.scheme != "https" or u.hostname != PAPER_HOST:
            raise PaperGuardError(f"refusing to send a request to {u.netloc!r}")
        data = json.dumps(body).encode() if body is not None else None
        h = {**headers, "Content-Type": "application/json", "Accept": "application/json"}
        req = urllib.request.Request(url, data=data, method=method, headers=h)  # noqa: S310
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
                raw = r.read()
                return r.status, json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                return e.code, json.loads(raw) if raw else None
            except ValueError:
                return e.code, {"message": raw[:200].decode("utf-8", "replace")}
        except (TimeoutError, OSError) as e:
            raise TransportTimeout(str(e)) from e


def _t(s: str | None) -> datetime | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(UTC)


def to_order(d: dict[str, Any]) -> BrokerOrder:
    st = str(d.get("status", ""))
    status = {
        "new": "accepted", "accepted": "accepted", "pending_new": "accepted",
        "accepted_for_bidding": "accepted", "held": "accepted", "pending_cancel": "accepted",
        "partially_filled": "partially_filled", "filled": "filled",
        "canceled": "cancelled", "cancelled": "cancelled", "expired": "cancelled",
        "done_for_day": "cancelled", "rejected": "rejected", "suspended": "rejected",
    }.get(st, "accepted")  # fmt: skip
    px = d.get("filled_avg_price")
    return BrokerOrder(
        str(d.get("id", "")), str(d.get("client_order_id", "")), str(d.get("symbol", "")),
        str(d.get("side", "")), float(d.get("qty") or 0.0), str(d.get("type", "market")), status,
        float(d.get("filled_qty") or 0.0), float(px) if px is not None else None, 0.0,
        _t(d.get("submitted_at") or d.get("created_at")), _t(d.get("filled_at")),
    )  # fmt: skip


class AlpacaPaperBroker:
    name = "alpaca_paper"

    def __init__(
        self, key_id: str, secret: str, transport: HttpTransport, *, base_url: str = PAPER_BASE,
        sleep: Callable[[float], None] = time.sleep, attempts: int = 3, backoff_s: float = 0.5,
        timeout_s: float = 10.0,
    ) -> None:  # fmt: skip
        self.base = validate_paper_url(base_url)  # raises on any live or look-alike URL
        validate_paper_key(key_id)
        if not secret:
            raise PaperGuardError("the Alpaca paper secret is empty")
        self._h = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret}
        self._tr, self._sleep = transport, sleep
        self._attempts, self._backoff, self._timeout = attempts, backoff_s, timeout_s

    def _call(
        self, method: str, path: str, body: dict[str, Any] | None = None, *, order: bool = False
    ) -> tuple[int, Any]:
        url = self.base + path
        last = "no attempt"
        for i in range(self._attempts):
            try:
                code, doc = self._tr.request(method, url, self._h, body, self._timeout)
            except TransportTimeout as e:
                last = f"timeout: {e}"
            else:
                if code == 429 or code >= 500:
                    last = f"HTTP {code}"
                elif code in (401, 403) and not order:
                    raise BrokerError(f"Alpaca refused the keys (HTTP {code})")
                else:
                    return code, doc
            if i + 1 < self._attempts:
                self._sleep(self._backoff * (2**i))
        raise BrokerError(f"{method} {path} failed after {self._attempts} attempts ({last})")

    def account(self) -> Account:
        _, d = self._call("GET", "/v2/account")
        return Account(float(d["equity"]), float(d.get("cash", 0.0)))

    def positions(self) -> dict[str, BrokerPosition]:
        _, rows = self._call("GET", "/v2/positions")
        return {
            r["symbol"]: BrokerPosition(r["symbol"], float(r["qty"]), float(r.get("avg_entry_price") or 0))
            for r in rows or []
        }  # fmt: skip

    def submit_order(self, req: OrderRequest) -> BrokerOrder:
        body: dict[str, Any] = {
            "symbol": req.symbol, "qty": str(req.qty), "side": req.side, "type": req.type,
            "time_in_force": req.tif, "client_order_id": req.client_order_id,
        }  # fmt: skip
        if req.type == "limit":
            body["limit_price"] = str(req.limit_px)
        code, doc = self._call("POST", "/v2/orders", body, order=True)
        if code in (200, 201):
            return to_order(doc)
        msg = str((doc or {}).get("message", doc))
        if code == 422 and "client_order_id" in msg.lower():
            raise DuplicateClientOrderId(req.client_order_id)
        raise OrderRejected(msg, code)

    def get_order_by_client_id(self, client_order_id: str) -> BrokerOrder | None:
        q = urlencode({"client_order_id": client_order_id})
        code, doc = self._call("GET", f"/v2/orders:by_client_order_id?{q}")
        if code == 404:
            return None
        if code != 200:
            raise BrokerError(f"order lookup answered HTTP {code}")
        return to_order(doc)

    def list_orders(self, open_only: bool = False) -> list[BrokerOrder]:
        q = urlencode({"status": "open" if open_only else "all", "limit": 500})
        _, rows = self._call("GET", f"/v2/orders?{q}")
        return [to_order(r) for r in rows or []]

    def cancel_all(self) -> int:
        _, rows = self._call("DELETE", "/v2/orders")
        return len(rows or [])

    def flatten_all(self) -> int:
        n = self.cancel_all()
        _, rows = self._call("DELETE", "/v2/positions?cancel_orders=true")
        return n + len(rows or [])


def build_broker(
    cfg: Any, env: dict[str, str], transport: HttpTransport | None, **kw: Any
) -> AlpacaPaperBroker | None:
    """The Alpaca paper broker, or None when no keys are configured. With no keys this function
    never builds a transport and never touches the network."""
    kid, sec = env.get("ALPACA_KEY_ID", ""), env.get("ALPACA_SECRET", "")
    if not (kid and sec):
        return None
    return AlpacaPaperBroker(kid, sec, transport or UrllibTransport(), **kw)
