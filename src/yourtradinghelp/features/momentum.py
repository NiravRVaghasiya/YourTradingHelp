"""Core pack, momentum and oscillators (spec 6.2.2 B): RSI, ROC, Stochastic, StochRSI, Williams %R, CCI, z-score."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.features import _math
from yourtradinghelp.features.base import Indicator, IndicatorContext, n_params, register_indicator


def rsi_values(close: np.ndarray, n: int) -> np.ndarray:
    """Wilder RSI. avg gain and loss are seeded with the mean of the first n changes."""
    chg = np.full(len(close), np.nan)
    chg[1:] = np.diff(close)
    gain = _math.wilder(np.where(np.isnan(chg), np.nan, np.maximum(chg, 0.0)), n)
    loss = _math.wilder(np.where(np.isnan(chg), np.nan, np.maximum(-chg, 0.0)), n)
    out = np.full(len(close), np.nan)
    ok = ~np.isnan(gain)
    both0 = ok & (gain == 0) & (loss == 0)
    no_loss = ok & (loss == 0) & ~both0
    reg = ok & (loss != 0)
    out[reg] = 100.0 - 100.0 / (1.0 + gain[reg] / loss[reg])
    out[no_loss] = 100.0
    out[both0] = 50.0
    return out


@register_indicator
class RSI(Indicator):
    id = "rsi"
    category = "momentum"
    pack = "core"
    params_model = n_params(14)
    outputs: ClassVar[list[str]] = ["rsi"]
    reference = "Wilder (1978); flat series gives 50, no losses gives 100"

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        return pd.DataFrame(
            {"rsi": rsi_values(df["close"].to_numpy(), int(self.p.n))}, index=df.index
        )


@register_indicator
class ROC(Indicator):
    id = "roc"
    category = "momentum"
    pack = "core"
    params_model = n_params(12)
    outputs: ClassVar[list[str]] = ["roc"]
    reference = "Rate of change in percent: 100 * (close / close[n bars ago] - 1)"

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        c = df["close"]
        return pd.DataFrame({"roc": 100.0 * (c / c.shift(int(self.p.n)) - 1.0)}, index=df.index)


class StochParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    k: int = Field(14, ge=1)
    d: int = Field(3, ge=1)
    smooth: int = Field(3, ge=1)


@register_indicator
class Stochastic(Indicator):
    id = "stoch"
    category = "momentum"
    pack = "core"
    params_model = StochParams
    outputs: ClassVar[list[str]] = ["k", "d"]
    reference = (
        "Lane: slow stochastic. %K = SMA(smooth) of raw %K; %D = SMA(d) of %K; flat range gives 50"
    )

    def warmup(self) -> int:
        return int(self.p.k + self.p.smooth + self.p.d - 2)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        k, d, s = int(self.p.k), int(self.p.d), int(self.p.smooth)
        hh = df["high"].rolling(k, min_periods=k).max()
        ll = df["low"].rolling(k, min_periods=k).min()
        raw = 100.0 * _math.safe_div(df["close"] - ll, hh - ll, 0.5)
        slow_k = raw.rolling(s, min_periods=s).mean()
        return pd.DataFrame(
            {"k": slow_k, "d": slow_k.rolling(d, min_periods=d).mean()}, index=df.index
        )


@register_indicator
class StochRSI(Indicator):
    id = "stochrsi"
    category = "momentum"
    pack = "core"
    params_model = n_params(14)
    outputs: ClassVar[list[str]] = ["stochrsi"]
    reference = "Chande and Kroll: stochastic of the RSI over n bars, 0-100; flat window gives 50"

    def warmup(self) -> int:
        return 2 * int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        r = pd.Series(rsi_values(df["close"].to_numpy(), n), index=df.index)
        hh, ll = r.rolling(n, min_periods=n).max(), r.rolling(n, min_periods=n).min()
        return pd.DataFrame(
            {"stochrsi": 100.0 * _math.safe_div(r - ll, hh - ll, 0.5)}, index=df.index
        )


@register_indicator
class WilliamsR(Indicator):
    id = "williams_r"
    category = "momentum"
    pack = "core"
    params_model = n_params(14)
    outputs: ClassVar[list[str]] = ["williams_r"]
    reference = "Larry Williams: -100 * (HH - close) / (HH - LL); flat range gives -50"

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        hh = df["high"].rolling(n, min_periods=n).max()
        ll = df["low"].rolling(n, min_periods=n).min()
        return pd.DataFrame(
            {"williams_r": -100.0 * _math.safe_div(hh - df["close"], hh - ll, 0.5)}, index=df.index
        )


@register_indicator
class CCI(Indicator):
    id = "cci"
    category = "momentum"
    pack = "core"
    params_model = n_params(20)
    outputs: ClassVar[list[str]] = ["cci"]
    reference = (
        "Lambert: (TP - SMA(TP)) / (0.015 * mean absolute deviation); zero deviation gives 0"
    )

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        tp = (df["high"] + df["low"] + df["close"]) / 3.0
        ma = tp.rolling(n, min_periods=n).mean()
        mad = tp.rolling(n, min_periods=n).apply(lambda w: np.abs(w - w.mean()).mean(), raw=True)
        return pd.DataFrame({"cci": _math.safe_div(tp - ma, 0.015 * mad, 0.0)}, index=df.index)


@register_indicator
class ZScore(Indicator):
    id = "zscore"
    category = "momentum"
    pack = "core"
    params_model = n_params(20)
    outputs: ClassVar[list[str]] = ["zscore"]
    reference = "(close - SMA(n)) / population std(n); zero std gives 0"

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        c = df["close"]
        ma = c.rolling(n, min_periods=n).mean()
        sd = c.rolling(n, min_periods=n).std(ddof=0)
        return pd.DataFrame({"zscore": _math.safe_div(c - ma, sd, 0.0)}, index=df.index)
