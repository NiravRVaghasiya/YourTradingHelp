"""Order generation from a portfolio plan (spec 6.10, Lifecycle)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from yourtradinghelp.core import clock
from yourtradinghelp.core.ids import stable_hash

MAX_AGE_BARS = 2  # a signal older than this many bar intervals is stale
TF_SECONDS = {
    "1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400,
    "1w": 604800, "1M": 2592000,
}  # fmt: skip


@dataclass(frozen=True)
class PlannedOrder:
    symbol: str
    side: str  # buy | sell
    intent: str  # entry | exit | rebalance | flatten
    seq: int
    qty: float


def client_order_id(
    profile_id: str, scan_id: str, symbol: str, side: str, intent: str, seq: int
) -> str:
    """Deterministic: the same plan gives the same ids (spec 6.10)."""
    return "tdos-" + stable_hash(profile_id, scan_id, symbol, side, intent, seq, length=24)


def qty_step(asset_class: str) -> float:
    return 1e-6 if asset_class == "crypto" else 1.0


def round_toward_zero(x: float, step: float) -> float:
    return math.copysign(math.floor(abs(x) / step + 1e-9) * step, x)


def generate_orders(
    weights: dict[str, float],
    held: dict[str, float],
    prices: dict[str, float],
    equity: float,
    *,
    watchlist: list[str],
    asset_class: str,
    allow_short: bool,
) -> list[PlannedOrder]:
    """Orders that move `held` (signed quantities) to the plan's weights.

    Only symbols on the profile's watchlist can trade. A held symbol absent from the plan is
    closed (`exit`). `seq` is the order's index in the symbol-sorted list.
    """
    step = qty_step(asset_class)
    out: list[PlannedOrder] = []
    for sym in sorted((set(weights) | set(held)) & set(watchlist)):
        px = prices.get(sym)
        if not px or px <= 0:
            continue
        w = weights.get(sym, 0.0)
        if w < 0 and not allow_short:
            w = 0.0
        target = round_toward_zero(w * equity / px, step)
        cur = held.get(sym, 0.0)
        dq = target - cur
        if abs(dq) < step - 1e-12:
            continue
        intent = "entry" if abs(cur) < 1e-12 else "exit" if abs(target) < 1e-12 else "rebalance"
        out.append(PlannedOrder(sym, "buy" if dq > 0 else "sell", intent, len(out), abs(dq)))
    return out


def next_open(profile: Any, close_ts: datetime) -> datetime:
    """UTC instant of the first bar of the profile that opens at or after `close_ts`."""
    d = close_ts.astimezone(UTC).date()
    for k in range(0, 8):
        day = d + timedelta(days=k)
        if profile.timeframe == "1d" or profile.timeframe in ("1w", "1M"):
            if clock.is_session_day(profile.calendar, day):
                o = clock.daily_bounds(profile.calendar, day)[0]
                if o >= close_ts:
                    return o
        elif clock.is_session_day(profile.calendar, day):
            g = clock.bar_grid(profile.calendar, day, day, profile.timeframe)
            for t in g["ts"]:
                tt: datetime = t.to_pydatetime()
                if tt >= close_ts:
                    return tt
    fallback: datetime = close_ts + timedelta(seconds=TF_SECONDS.get(profile.timeframe, 86400))
    return fallback


def is_stale(profile: Any, close_ts: datetime, now: datetime) -> str | None:
    """Reason an order of the scan bar closing at `close_ts` must not be sent at `now`."""
    if now >= next_open(profile, close_ts):
        return "its target open has passed"
    age = (now - close_ts).total_seconds()
    if age > MAX_AGE_BARS * TF_SECONDS.get(profile.timeframe, 86400):
        return f"the signal is older than {MAX_AGE_BARS} bar intervals"
    return None
