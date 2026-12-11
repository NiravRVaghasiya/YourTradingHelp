"""Reconciliation (spec 6.10, `reconcile.py`): broker records against the engine's records.

Run after every fill and at the session close. Any mismatch trips the kill switch.
An engine order still `pending` that the broker already has is NOT a mismatch: it is the
crash-between-send-and-status case, adopted by the engine before anything is sent.
"""

from __future__ import annotations

from dataclasses import dataclass

from yourtradinghelp.paper.types import BrokerOrder, BrokerPosition

QTY_TOL = 1e-6
ID_PREFIX = "tdos-"


@dataclass(frozen=True)
class Mismatch:
    kind: str  # position | order_status | unknown_order | lost_order
    subject: str
    detail: str


def compare(
    broker_positions: dict[str, BrokerPosition],
    engine_positions: dict[str, float],
    broker_orders: dict[str, BrokerOrder],
    engine_orders: dict[str, str],  # client_order_id -> status
) -> list[Mismatch]:
    out: list[Mismatch] = []
    for sym in sorted(set(broker_positions) | set(engine_positions)):
        b = broker_positions[sym].qty if sym in broker_positions else 0.0
        e = engine_positions.get(sym, 0.0)
        if abs(b - e) > QTY_TOL:
            out.append(Mismatch("position", sym, f"broker {b:g}, engine {e:g}"))
    for coid, status in sorted(engine_orders.items()):
        bo = broker_orders.get(coid)
        if status in ("filled", "cancelled", "rejected") and bo is None:
            out.append(Mismatch("lost_order", coid, f"engine says {status}, broker has no order"))
        elif status == "sent" and bo is None:
            out.append(Mismatch("lost_order", coid, "engine says sent, broker has no order"))
        elif bo is not None and status == "filled" and bo.status != "filled":
            out.append(Mismatch("order_status", coid, f"engine filled, broker {bo.status}"))
    for coid, bo in sorted(broker_orders.items()):
        if coid.startswith(ID_PREFIX) and coid not in engine_orders:
            out.append(Mismatch("unknown_order", coid, f"broker has {bo.symbol} {bo.status}"))
    return out
