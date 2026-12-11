"""Pack L, crypto (spec 6.2.7), market pack `crypto`.

Built: funding rate and its percentile over 90 days, open interest and its change, futures basis
against spot, the exchange's long/short ratio and weekend vs weekday volatility. Funding, open
interest, basis and the ratio come from stored series (`data/market_context.py`, ccxt-format rows),
used from their `available_from`. Deferred: MVRV and NVT (optional on-chain data, no free source
wired; deviation 114). The Mayer Multiple lives in pack I and UTC-day session ranges in pack G.
Never verified against a live exchange.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.core.enums import AssetClass
from yourtradinghelp.features._ctx import asof_frame, asof_value, asof_with_pct, get_series
from yourtradinghelp.features.base import Category, Indicator, IndicatorContext, register_indicator

PACK = "crypto"


def _frame(df: pd.DataFrame, cols: Mapping[str, object]) -> pd.DataFrame:
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()}, index=df.index)


class _Mixin:
    category: ClassVar[Category] = "positioning"
    pack: ClassVar[str] = PACK
    asset_classes: ClassVar[set[AssetClass]] = {"crypto"}


class FundingParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(270, ge=9)  # 90 days of 8-hour funding periods


@register_indicator
class Funding(_Mixin, Indicator):
    id = "funding"
    inputs: ClassVar[set] = {"ohlcv", "context"}  # type: ignore[type-arg]
    params_model = FundingParams
    outputs: ClassVar[list[str]] = ["rate", "pct90"]
    reference = (
        "Perpetual funding rate (positive = longs pay) and its percentile among the last n "
        "funding periods (default 270 = 90 days); crowded longs sit near 1, crowded shorts near 0"
    )

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        a = asof_with_pct(df, ctx, "FUNDING", int(self.p.n))
        return _frame(df, {"rate": a["value"], "pct90": a["pct"]})


class OiParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    k: int = Field(3, ge=1)  # observations back for the change


@register_indicator
class OpenInterest(_Mixin, Indicator):
    id = "open_interest"
    inputs: ClassVar[set] = {"ohlcv", "context"}  # type: ignore[type-arg]
    params_model = OiParams
    outputs: ClassVar[list[str]] = ["oi", "oi_chg"]
    reference = (
        "Open interest and its relative change over the last k stored observations: rising with "
        "price is new money, rising against price is positioning for a reversal, falling is covering"
    )

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        s = get_series(ctx, "OI")
        if s is None:
            nan = np.full(len(df), np.nan)
            return _frame(df, {"oi": nan, "oi_chg": nan})
        s = s.assign(chg=s["value"].astype(float).pct_change(int(self.p.k)))
        a = asof_frame(df, s, ["value", "chg"])
        return _frame(df, {"oi": a["value"], "oi_chg": a["chg"]})


@register_indicator
class Basis(_Mixin, Indicator):
    id = "basis"
    inputs: ClassVar[set] = {"ohlcv", "context"}  # type: ignore[type-arg]
    outputs: ClassVar[list[str]] = ["basis_pct"]
    reference = (
        "Futures basis: the stored perpetual or quarterly futures price (series FUT) over the spot "
        "close minus 1, in percent; high positive values show demand for leverage"
    )

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        fut = asof_value(df, ctx, "FUT")
        return _frame(df, {"basis_pct": 100.0 * (fut / df["close"].to_numpy(float) - 1.0)})


@register_indicator
class LongShortRatio(_Mixin, Indicator):
    id = "long_short_ratio"
    inputs: ClassVar[set] = {"ohlcv", "context"}  # type: ignore[type-arg]
    outputs: ClassVar[list[str]] = ["ratio"]
    reference = "Retail long/short account ratio where the exchange reports it (series LSR)"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        return _frame(df, {"ratio": asof_value(df, ctx, "LSR")})


class WeekendParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(540, ge=20)  # bars in the window (90 days of 4h bars)


@register_indicator
class WeekendVol(_Mixin, Indicator):
    id = "weekend_vol"
    category = "volatility"
    params_model = WeekendParams
    outputs: ClassVar[list[str]] = ["weekend", "weekday", "ratio"]
    reference = (
        "Root mean square bar return on UTC weekends and on weekdays over the last n bars, and "
        "their ratio: the structure of a market that never closes"
    )

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        r2 = df["close"].astype(float).apply(np.log).diff() ** 2
        dow = pd.DatetimeIndex(df.index).tz_convert("UTC").dayofweek
        wk = pd.Series(dow >= 5, index=df.index)
        n = int(self.p.n)
        mp = max(5, n // 10)
        we = np.sqrt(r2.where(wk).rolling(n, min_periods=mp).mean())
        wd = np.sqrt(r2.where(~wk).rolling(n, min_periods=mp).mean())
        return _frame(df, {"weekend": we, "weekday": wd, "ratio": we / wd.where(wd > 0)})
