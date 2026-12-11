"""Core data contracts (spec section 5).

All instants are timezone-aware and normalised to UTC. A naive datetime is rejected at the
boundary, so a local wall-clock time can never enter the system (spec 3.1, G2).
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from yourtradinghelp.core.enums import (
    Action,
    AssetClass,
    Family,
    Regime,
    Style,
    Timeframe,
)

__all__ = [
    "Action",
    "AssetClass",
    "BacktestResult",
    "Bar",
    "EnsembleSignal",
    "Family",
    "Leg",
    "PositionPlan",
    "Regime",
    "Signal",
    "Style",
    "Timeframe",
    "Trade",
    "UtcDatetime",
]


def _to_utc(v: datetime) -> datetime:
    if v.tzinfo is None or v.utcoffset() is None:
        raise ValueError("naive datetime not allowed: instants must be timezone-aware")
    return v.astimezone(UTC)


UtcDatetime = Annotated[datetime, AfterValidator(_to_utc)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Bar(_Model):
    symbol: str
    ts: UtcDatetime  # UTC bar open instant
    close_ts: UtcDatetime  # UTC instant the bar is final; cross-timeframe joins use this
    timeframe: Timeframe
    session: Literal["pre", "regular", "post", "24h"] = "regular"
    open: float
    high: float
    low: float
    close: float
    volume: float
    adj_close: float | None = None
    fetched_at: UtcDatetime | None = None
    is_final: bool = False
    source: str

    @model_validator(mode="after")
    def _check(self) -> Bar:
        if self.close_ts <= self.ts:
            raise ValueError("close_ts must be after ts")
        prices = [self.open, self.high, self.low, self.close]
        if any(not math.isfinite(p) or p < 0 for p in prices) or self.volume < 0:
            raise ValueError("negative or non-finite price/volume")
        if self.high < max(self.open, self.close) or self.low > min(self.open, self.close):
            raise ValueError("high/low inconsistent with open/close")
        return self


class Leg(_Model):  # used by pairs signals (strategy 34)
    symbol: str
    side: Literal["LONG", "SHORT"]
    weight: float  # hedge ratio applied, signed


class Signal(_Model):
    symbol: str
    ts: UtcDatetime  # bar the decision is made on (close of that bar)
    timeframe: Timeframe
    profile_id: str
    strategy_key: str  # parametrised key, e.g. "sma_cross@20_50"
    family: Family
    action: Action
    confidence: float = Field(ge=0, le=1)
    reason: str  # deterministic, human-readable
    evidence: dict[str, float]  # the exact numbers behind the reason
    horizon_days: int = 1
    legs: list[Leg] | None = None  # pairs signals only; symbol is then the pair id


class PositionPlan(_Model):
    entry_ref: float  # next-open estimate = last close
    stop: float
    target: float
    size_pct_equity: float  # 0..max_position_pct
    risk_pct_equity: float


class EnsembleSignal(_Model):
    symbol: str
    ts: UtcDatetime
    timeframe: Timeframe
    profile_id: str
    action: Action
    score: float = Field(ge=-1, le=1)
    confidence: float = Field(ge=0, le=1)
    regime: Regime
    votes: list[Signal]
    weights: dict[str, float]
    sizing: PositionPlan | None = None


class Trade(_Model):
    symbol: str
    strategy_key: str
    pair_id: str | None = None
    entry_ts: UtcDatetime
    entry_px: float
    exit_ts: UtcDatetime | None
    exit_px: float | None
    side: Literal["LONG", "SHORT"]
    qty: float
    fees: float
    slippage: float
    pnl: float | None
    exit_reason: str | None  # "signal" | "stop" | "target" | "eod"


class BacktestResult(_Model):
    run_id: str
    symbol: str
    strategy_key: str
    profile_id: str
    start: date
    end: date
    metrics: dict[str, float]
    benchmark_metrics: dict[str, float]
    equity_curve_ref: str
    n_trades: int
    params: dict[str, object]
    code_version: str
    config_hash: str
    seed: int
