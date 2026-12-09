"""Shared paper-trading types (spec 6.10)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol


class PaperError(RuntimeError):
    """Base class of every paper-trading error."""


class PaperGuardError(PaperError):
    """A safety rule refused the action (live URL, live-key shape, paper not enabled...)."""


class BrokerError(PaperError):
    """A broker operation failed after the client's own retries (counts towards the kill limit)."""


class OrderRejected(PaperError):
    """The broker refused one order (4xx validation). Not a broker error."""

    def __init__(self, reason: str, status: int | None = None) -> None:
        super().__init__(reason)
        self.reason, self.status = reason, status


class DuplicateClientOrderId(PaperError):
    """The broker already has an order under this client_order_id (HTTP 422 at Alpaca)."""


@dataclass(frozen=True)
class OrderRequest:
    client_order_id: str
    symbol: str
    side: str  # buy | sell
    qty: float
    type: str = "market"  # market | limit
    limit_px: float | None = None
    tif: str = "opg"  # market on open
    not_before: datetime | None = None  # local broker: fill at the first bar opening at or after


@dataclass
class BrokerOrder:
    broker_order_id: str
    client_order_id: str
    symbol: str
    side: str
    qty: float
    type: str
    status: str  # accepted | partially_filled | filled | cancelled | rejected
    filled_qty: float = 0.0
    fill_px: float | None = None
    fees: float = 0.0
    submitted_at: datetime | None = None
    filled_at: datetime | None = None


@dataclass
class BrokerPosition:
    symbol: str
    qty: float  # signed
    avg_px: float = 0.0


@dataclass
class Account:
    equity: float
    cash: float
    extra: dict[str, float] = field(default_factory=dict)


class Broker(Protocol):
    name: str

    def account(self) -> Account: ...
    def positions(self) -> dict[str, BrokerPosition]: ...
    def submit_order(self, req: OrderRequest) -> BrokerOrder: ...
    def get_order_by_client_id(self, client_order_id: str) -> BrokerOrder | None: ...
    def list_orders(self, open_only: bool = False) -> list[BrokerOrder]: ...
    def cancel_all(self) -> int: ...
    def flatten_all(self) -> int: ...
