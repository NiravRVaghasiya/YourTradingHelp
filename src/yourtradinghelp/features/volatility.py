"""Core pack, volatility (spec 6.2.2 C): ATR, Bollinger Bands, Keltner, close-to-close realized vol."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.features import _math
from yourtradinghelp.features.base import Indicator, IndicatorContext, n_params, register_indicator


@register_indicator
class ATR(Indicator):
    id = "atr"
    category = "volatility"
    pack = "core"
    params_model = n_params(14)
    outputs: ClassVar[list[str]] = ["atr"]
    reference = "Wilder (1978): Wilder-smoothed true range, seeded with the mean of the first n TRs"

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        return pd.DataFrame({"atr": _math.atr_wilder(df, int(self.p.n))}, index=df.index)


class BbParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(20, ge=2)
    k: float = Field(2.0, gt=0)


@register_indicator
class Bollinger(Indicator):
    id = "bbands"
    category = "volatility"
    pack = "core"
    params_model = BbParams
    outputs: ClassVar[list[str]] = ["mid", "upper", "lower", "pct_b", "bandwidth"]
    reference = (
        "Bollinger: SMA(n) +/- k population std; %B = (close-lower)/(upper-lower), 0.5 if flat"
    )

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n, k = int(self.p.n), float(self.p.k)
        c = df["close"]
        mid = c.rolling(n, min_periods=n).mean()
        sd = c.rolling(n, min_periods=n).std(ddof=0)
        up, lo = mid + k * sd, mid - k * sd
        return pd.DataFrame(
            {
                "mid": mid,
                "upper": up,
                "lower": lo,
                "pct_b": _math.safe_div(c - lo, up - lo, 0.5),
                "bandwidth": _math.safe_div(up - lo, mid, 0.0),
            },
            index=df.index,
        )


class KeltnerParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(20, ge=1)
    atr_n: int = Field(10, ge=1)
    mult: float = Field(2.0, gt=0)


@register_indicator
class Keltner(Indicator):
    id = "keltner"
    category = "volatility"
    pack = "core"
    params_model = KeltnerParams
    outputs: ClassVar[list[str]] = ["mid", "upper", "lower"]
    reference = "Keltner (Raschke variant): EMA(n) +/- mult * ATR(atr_n)"

    def warmup(self) -> int:
        return int(max(self.p.n, self.p.atr_n + 1))

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        mid = _math.ema(df["close"].to_numpy(), int(self.p.n))
        atr = _math.atr_wilder(df, int(self.p.atr_n))
        return pd.DataFrame(
            {"mid": mid, "upper": mid + self.p.mult * atr, "lower": mid - self.p.mult * atr},
            index=df.index,
        )


class RvParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(20, ge=2)
    periods: int = Field(252, ge=1)


@register_indicator
class RealizedVol(Indicator):
    id = "realized_vol"
    category = "volatility"
    pack = "core"
    params_model = RvParams
    outputs: ClassVar[list[str]] = ["rv"]
    reference = "Annualised sample std (ddof 1) of close-to-close log returns over n bars"

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        r = np.log(df["close"]).diff()
        return pd.DataFrame(
            {"rv": r.rolling(n, min_periods=n).std(ddof=1) * np.sqrt(self.p.periods)},
            index=df.index,
        )
