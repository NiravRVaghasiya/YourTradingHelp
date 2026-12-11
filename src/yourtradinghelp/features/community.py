"""`community` pack (subset, spec 6.2.2): ALMA, zero-lag EMA, Vortex, Fisher Transform, WaveTrend.

Only causal, non-repainting versions are included. Each is on probation until the scorecard
(Week 3) shows it adds something over `core`. QQE, Schaff TC, VA-CCI and DI-StochRSI are deferred.
"""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.features import _math
from yourtradinghelp.features.base import Indicator, IndicatorContext, n_params, register_indicator


class AlmaParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(9, ge=2)
    offset: float = Field(0.85, ge=0, le=1)
    sigma: float = Field(6.0, gt=0)


@register_indicator
class ALMA(Indicator):
    id = "alma"
    category = "trend"
    pack = "community"
    params_model = AlmaParams
    outputs: ClassVar[list[str]] = ["alma"]
    reference = "Legoux and Kouzis-Loukas: Gaussian-weighted MA with window offset and sigma"

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        m, s = self.p.offset * (n - 1), n / self.p.sigma
        w = np.exp(-((np.arange(n) - m) ** 2) / (2 * s * s))
        w /= w.sum()
        out = np.full(len(df), np.nan)
        c = df["close"].to_numpy()
        if len(c) >= n:
            out[n - 1 :] = np.lib.stride_tricks.sliding_window_view(c, n) @ w
        return pd.DataFrame({"alma": out}, index=df.index)


@register_indicator
class ZLEMA(Indicator):
    id = "zlema"
    category = "trend"
    pack = "community"
    params_model = n_params(20)
    outputs: ClassVar[list[str]] = ["zlema"]
    reference = "Ehlers and Way: EMA of 2*close - close[lag], lag = (n-1)//2, seeded with the SMA of the first n values"

    def warmup(self) -> int:
        return (int(self.p.n) - 1) // 2 + int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        lag = (n - 1) // 2
        c = df["close"]
        data = (2 * c - c.shift(lag)).to_numpy()
        return pd.DataFrame({"zlema": _math.ema(data, n)}, index=df.index)


@register_indicator
class Vortex(Indicator):
    id = "vortex"
    category = "trend"
    pack = "community"
    params_model = n_params(14)
    outputs: ClassVar[list[str]] = ["vi_plus", "vi_minus"]
    reference = "Botes and Siepman: VI+ = sum |H - L[-1]| / sum TR, VI- = sum |L - H[-1]| / sum TR over n bars"

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        h, lo, c = df["high"], df["low"], df["close"]
        vp = (h - lo.shift(1)).abs()
        vm = (lo - h.shift(1)).abs()
        tr = pd.Series(_math.true_range(h.to_numpy(), lo.to_numpy(), c.to_numpy()), index=df.index)
        s = tr.rolling(n, min_periods=n).sum()
        return pd.DataFrame(
            {
                "vi_plus": _math.safe_div(vp.rolling(n, min_periods=n).sum(), s, 1.0),
                "vi_minus": _math.safe_div(vm.rolling(n, min_periods=n).sum(), s, 1.0),
            },
            index=df.index,
        )


@register_indicator
class FisherTransform(Indicator):
    id = "fisher"
    category = "momentum"
    pack = "community"
    params_model = n_params(10)
    outputs: ClassVar[list[str]] = ["fisher", "trigger"]
    reference = "Ehlers: Fisher transform of the normalised median price; trigger is the previous value. Recursion starts at zero at the first valid bar and forgets it geometrically"

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        hl2 = ((df["high"] + df["low"]) / 2).to_numpy()
        hh = df["high"].rolling(n, min_periods=n).max().to_numpy()
        ll = df["low"].rolling(n, min_periods=n).min().to_numpy()
        fish, trig = np.full(len(hl2), np.nan), np.full(len(hl2), np.nan)
        v, f = 0.0, 0.0
        for i in range(n - 1, len(hl2)):
            norm = 0.0 if hh[i] == ll[i] else (hl2[i] - ll[i]) / (hh[i] - ll[i]) - 0.5
            v = min(0.999, max(-0.999, 0.66 * 2 * norm + 0.67 * v))
            trig[i] = f
            f = 0.5 * math.log((1 + v) / (1 - v)) + 0.5 * f
            fish[i] = f
        return pd.DataFrame({"fisher": fish, "trigger": trig}, index=df.index)


class WtParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n1: int = Field(10, ge=2)
    n2: int = Field(21, ge=2)


@register_indicator
class WaveTrend(Indicator):
    id = "wavetrend"
    category = "momentum"
    pack = "community"
    params_model = WtParams
    outputs: ClassVar[list[str]] = ["wt1", "wt2"]
    reference = "LazyBear WaveTrend: channel index of hlc3 smoothed by EMA(n2); wt2 = SMA(wt1, 4); zero deviation gives 0"

    def warmup(self) -> int:
        return 2 * int(self.p.n1) + int(self.p.n2) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n1, n2 = int(self.p.n1), int(self.p.n2)
        ap = ((df["high"] + df["low"] + df["close"]) / 3).to_numpy()
        esa = _math.ema(ap, n1)
        d = _math.ema(np.abs(ap - esa), n1)
        ci = np.where(d > 0, (ap - esa) / (0.015 * np.where(d > 0, d, 1.0)), 0.0)
        ci = np.where(np.isnan(d), np.nan, ci)
        wt1 = _math.ema(ci, n2)
        wt2 = pd.Series(wt1).rolling(4, min_periods=4).mean().to_numpy()
        return pd.DataFrame({"wt1": wt1, "wt2": wt2}, index=df.index)
