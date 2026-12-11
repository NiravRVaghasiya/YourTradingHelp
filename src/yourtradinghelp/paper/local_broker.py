"""Local paper broker (spec 6.10): fills at the next bar's open with the profile's cost model.

It is a separate account from the engine's records: its ledger is a JSON file in the data
directory (`paper_local_broker.json`), so the engine's reconciliation compares two real
ledgers, and `paper kill` can flatten it without opening the database. The fill price, the
fee and the short carry come from the same cost model objects the backtest uses
(`buy_price`, `sell_price`, `fee`, `holding_cost`), so a fill equals the backtest's fill on
the same bar. Works offline.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from yourtradinghelp.paper.types import (
    Account,
    BrokerOrder,
    BrokerPosition,
    DuplicateClientOrderId,
    OrderRejected,
    OrderRequest,
)

START_EQUITY = 100_000.0  # the backtest's starting cash (portfolio_bt)
OpenPx = Callable[[str, datetime], tuple[datetime, float] | None]


def _iso(ts: datetime | None) -> str | None:
    return ts.astimezone(UTC).isoformat() if ts else None


def _ts(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


class LocalBroker:
    name = "local"

    def __init__(
        self, path: Path, *, open_px: OpenPx, cost_of: Callable[[str], Any],
        start_equity: float = START_EQUITY,
    ) -> None:  # fmt: skip
        self.path = Path(path)
        self._open_px, self._cost_of = open_px, cost_of
        if self.path.exists():
            self.s: dict[str, Any] = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.s = {
                "cash": float(start_equity),
                "positions": {},
                "orders": {},
                "marks": {},
                "n": 0,
            }
            self._save()

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.s), encoding="utf-8")
        tmp.replace(self.path)

    # ---- reads ------------------------------------------------------------------------
    def _order(self, d: dict[str, Any]) -> BrokerOrder:
        return BrokerOrder(
            d["id"], d["coid"], d["symbol"], d["side"], d["qty"], d["type"], d["status"],
            d["filled_qty"], d["fill_px"], d["fees"], _ts(d["submitted_at"]), _ts(d["filled_at"]),
        )  # fmt: skip

    def account(self) -> Account:
        eq = self.s["cash"] + sum(
            p["qty"] * self.s["marks"].get(sym, p["avg_px"])
            for sym, p in self.s["positions"].items()
        )
        return Account(float(eq), float(self.s["cash"]))

    def positions(self) -> dict[str, BrokerPosition]:
        return {
            sym: BrokerPosition(sym, float(p["qty"]), float(p["avg_px"]))
            for sym, p in self.s["positions"].items()
            if abs(p["qty"]) > 1e-9
        }

    def get_order_by_client_id(self, client_order_id: str) -> BrokerOrder | None:
        d = self.s["orders"].get(client_order_id)
        return self._order(d) if d else None

    def list_orders(self, open_only: bool = False) -> list[BrokerOrder]:
        rows = [self._order(d) for d in self.s["orders"].values()]
        return [o for o in rows if not open_only or o.status in ("accepted", "partially_filled")]

    # ---- writes -----------------------------------------------------------------------
    def submit_order(self, req: OrderRequest) -> BrokerOrder:
        if req.client_order_id in self.s["orders"]:
            raise DuplicateClientOrderId(req.client_order_id)
        if req.qty <= 0 or req.side not in ("buy", "sell"):
            raise OrderRejected("quantity must be positive and side buy or sell")
        if req.type != "market":
            raise OrderRejected("the local broker takes market-on-open orders only")
        self.s["n"] += 1
        self.s["orders"][req.client_order_id] = {
            "id": f"L{self.s['n']:06d}", "coid": req.client_order_id, "symbol": req.symbol,
            "side": req.side, "qty": float(req.qty), "type": req.type, "status": "accepted",
            "filled_qty": 0.0, "fill_px": None, "fees": 0.0,
            "submitted_at": _iso(datetime.now(UTC)), "filled_at": None,
            "not_before": _iso(req.not_before),
        }  # fmt: skip
        self._save()
        return self._order(self.s["orders"][req.client_order_id])

    def _apply(self, symbol: str, signed_qty: float, px: float) -> None:
        p = self.s["positions"].setdefault(symbol, {"qty": 0.0, "avg_px": 0.0})
        new = p["qty"] + signed_qty
        if abs(new) < 1e-9:
            p["qty"], p["avg_px"] = 0.0, 0.0
        elif p["qty"] == 0 or (p["qty"] > 0) == (signed_qty > 0):
            p["avg_px"] = (p["avg_px"] * abs(p["qty"]) + px * abs(signed_qty)) / abs(new)
            p["qty"] = new
        elif abs(signed_qty) > abs(p["qty"]):  # flipped through zero
            p["qty"], p["avg_px"] = new, px
        else:
            p["qty"] = new

    def _fill(self, d: dict[str, Any], raw_px: float, when: datetime) -> None:
        cost = self._cost_of(d["symbol"])
        buy = d["side"] == "buy"
        px = cost.buy_price(raw_px) if buy else cost.sell_price(raw_px)
        fee = cost.fee(d["qty"] * px)
        self.s["cash"] -= (d["qty"] * px if buy else -d["qty"] * px) + fee
        self._apply(d["symbol"], d["qty"] if buy else -d["qty"], px)
        d.update(status="filled", filled_qty=d["qty"], fill_px=px, fees=fee, filled_at=_iso(when))

    def process(self, now: datetime | None = None) -> int:
        """Fill every accepted order whose next bar has opened (at or before `now`)."""
        n = 0
        for d in sorted(self.s["orders"].values(), key=lambda x: x["id"]):
            if d["status"] != "accepted":
                continue
            nb = _ts(d["not_before"]) or datetime.min.replace(tzinfo=UTC)
            got = self._open_px(d["symbol"], nb)
            if got is None:
                continue
            when, raw = got
            if now is not None and when > now:
                continue  # the bar has not opened yet
            self._fill(d, raw, when)
            n += 1
        if n:
            self._save()
        return n

    def set_marks(self, marks: dict[str, float]) -> None:
        self.s["marks"].update({k: float(v) for k, v in marks.items()})
        self._save()

    def carry(self, day: datetime, closes: dict[str, float], periods: int) -> float:
        """Daily short carry, the same `holding_cost` call the backtest makes."""
        total = 0.0
        for sym, p in self.s["positions"].items():
            if p["qty"] < 0 and sym in closes:
                c = self._cost_of(sym).holding_cost(
                    day, day + timedelta(days=1), -p["qty"], closes[sym], -1, 365.0 / periods
                )
                self.s["cash"] -= c
                total += c
        if total:
            self._save()
        return total

    def cancel_all(self) -> int:
        n = 0
        for d in self.s["orders"].values():
            if d["status"] == "accepted":
                d["status"] = "cancelled"
                n += 1
        self._save()
        return n

    def flatten_all(self) -> int:
        """Cancel everything, then close every position at the last mark (with costs)."""
        self.cancel_all()
        n = 0
        now = datetime.now(UTC)
        for sym, p in list(self.s["positions"].items()):
            if abs(p["qty"]) < 1e-9:
                continue
            mark = self.s["marks"].get(sym, p["avg_px"])
            self.s["n"] += 1
            d = {
                "id": f"L{self.s['n']:06d}", "coid": f"flatten-{self.s['n']}", "symbol": sym,
                "side": "sell" if p["qty"] > 0 else "buy", "qty": abs(p["qty"]), "type": "market",
                "status": "accepted", "filled_qty": 0.0, "fill_px": None, "fees": 0.0,
                "submitted_at": _iso(now), "filled_at": None, "not_before": None,
            }  # fmt: skip
            self._fill(d, mark, now)
            self.s["orders"][d["coid"]] = d
            n += 1
        self._save()
        return n
