"""Indicator contract and registration (spec 6.2.1).

An indicator is a plugin: one class, registered with `@register_indicator`. `compute` must be
causal: row t may only use rows <= t (and context values published by t). The base class
enforces the output shape and the warmup contract, so a wrongly implemented indicator fails
loudly instead of leaking NaNs or look-ahead into strategies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, TypeVar

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, create_model

from yourtradinghelp.core.enums import AssetClass, Style, Timeframe

Category = Literal[
    "trend", "momentum", "volatility", "volume", "statistical", "context",
    "session", "pattern", "positioning", "fundamental",
]  # fmt: skip
OHLCV = ("open", "high", "low", "close", "volume")


class IndicatorError(RuntimeError):
    """An indicator broke its contract or was misused."""


@dataclass
class IndicatorContext:
    """Extra inputs: benchmark bars and published-by-`available_from` context series."""

    benchmark: pd.DataFrame | None = None
    context: dict[str, pd.DataFrame] = field(default_factory=dict)
    calendar: str | None = None  # session-aware indicators (pack G) need the profile calendar
    sessions: dict[str, Any] = field(default_factory=dict)  # config `sessions` (Tokyo, London, NY)
    spread: float | None = None  # instruments.yaml spread in price units (spread_atr)
    timeframe: str | None = None  # bar size of the frame (htf indicators resample from it)
    symbol: str | None = None
    pip_size: float | None = None  # instruments.yaml pip in price units (round-number levels)
    # Other symbols' bars on the same timeframe (watchlist plus configured universe), for pack K
    # (currency strength, dollar proxy), pack M (ratios) and pack N (breadth). Missing symbols
    # are simply absent: indicators use what is there and say how many symbols they saw.
    universe: dict[str, pd.DataFrame] = field(default_factory=dict)


class NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


def n_params(default: int, name: str = "n") -> type[BaseModel]:
    return create_model(  # type: ignore[call-overload,no-any-return]
        "Params", __config__=ConfigDict(extra="forbid"), **{name: (int, Field(default, ge=1))}
    )


class Indicator(ABC):
    id: ClassVar[str]
    category: ClassVar[Category]
    pack: ClassVar[str]
    inputs: ClassVar[set[Literal["ohlcv", "benchmark", "context"]]] = {"ohlcv"}
    causal: ClassVar[bool] = True  # False = repaints: display-only, blocked from strategies and ML
    params_model: ClassVar[type[BaseModel]] = NoParams
    outputs: ClassVar[list[str]]
    reference: ClassVar[str]
    styles: ClassVar[set[Style]] = {"position", "swing", "day", "scalp"}
    asset_classes: ClassVar[set[AssetClass]] = {"equity", "etf_index", "fx", "crypto", "commodity"}
    timeframes: ClassVar[tuple[Timeframe, Timeframe]] = ("1m", "1M")
    needs_session: ClassVar[bool] = False
    volume_kind: ClassVar[Literal["none", "real", "tick_ok"]] = "none"

    def __init__(self, **params: Any) -> None:
        self.p: Any = self.params_model(**params)

    @property
    def key(self) -> str:
        vals = "_".join(str(v) for v in self.p.model_dump().values())
        return f"{self.id}@{vals}" if vals else self.id

    @abstractmethod
    def warmup(self) -> int:
        """Bars needed before the first valid value (that value sits at index warmup-1)."""

    @abstractmethod
    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        """Row t may only use rows <= t (and context values published by t)."""

    def run(self, df: pd.DataFrame, ctx: IndicatorContext | None = None) -> pd.DataFrame:
        """compute() plus contract enforcement. Always call this, never compute() directly."""
        missing = [c for c in OHLCV if c not in df.columns]
        if missing:
            raise IndicatorError(f"{self.id}: input lacks columns {missing}")
        out = self.compute(df, ctx or IndicatorContext())
        if list(out.columns) != self.outputs:
            raise IndicatorError(
                f"{self.id}: outputs {list(out.columns)} != declared {self.outputs}"
            )
        if len(out) != len(df) or not out.index.equals(df.index):
            raise IndicatorError(f"{self.id}: output index differs from input")
        out = out.astype(float)
        w = self.warmup()
        if w > 1:
            out.iloc[: min(w - 1, len(out))] = np.nan  # nothing is valid before warmup
        return out


FeatureParams = tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class FeatureSpec:
    """A requested feature: indicator id + params. Columns are named `<alias>.<output>`."""

    indicator: str
    params: FeatureParams = ()
    alias: str = ""

    @property
    def name(self) -> str:
        return self.alias or self.indicator

    def kwargs(self) -> dict[str, Any]:
        return dict(self.params)

    def col(self, output: str) -> str:
        return f"{self.name}.{output}"


def feature(indicator: str, alias: str = "", **params: Any) -> FeatureSpec:
    return FeatureSpec(indicator, tuple(sorted(params.items())), alias)


_REGISTRY: dict[str, type[Indicator]] = {}
T = TypeVar("T", bound=type[Indicator])


def register_indicator(cls: T) -> T:
    for attr in ("id", "category", "pack", "outputs", "reference"):
        if not hasattr(cls, attr):
            raise IndicatorError(f"{cls.__name__} lacks required attribute {attr!r}")
    if cls.id in _REGISTRY and _REGISTRY[cls.id] is not cls:
        raise IndicatorError(f"duplicate indicator id {cls.id!r}")
    _REGISTRY[cls.id] = cls
    return cls


def registry() -> dict[str, type[Indicator]]:
    return _REGISTRY
