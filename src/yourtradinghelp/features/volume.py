"""Core pack, volume and money flow (spec 6.2.2 D): OBV, A/D line, Chaikin Money Flow, MFI.

All four run on FX tick volume as a proxy (`volume_kind = tick_ok`).
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd

from yourtradinghelp.features import _math
from yourtradinghelp.features.base import Indicator, IndicatorContext, n_params, register_indicator


def _clv(df: pd.DataFrame) -> pd.Series:
    """Close location value in [-1, 1]; 0 when high == low."""
    return _math.safe_div(
        (df["close"] - df["low"]) - (df["high"] - df["close"]), df["high"] - df["low"], 0.0
    )


@register_indicator
class OBV(Indicator):
    id = "obv"
    category = "volume"
    pack = "core"
    outputs: ClassVar[list[str]] = ["obv"]
    reference = "Granville: cumulative volume signed by the close change; starts at 0"
    volume_kind = "tick_ok"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        sign = pd.Series(np.sign(df["close"].diff()), index=df.index).fillna(0.0)
        return pd.DataFrame({"obv": (sign * df["volume"]).cumsum()}, index=df.index)


@register_indicator
class ADLine(Indicator):
    id = "ad_line"
    category = "volume"
    pack = "core"
    outputs: ClassVar[list[str]] = ["ad"]
    reference = "Chaikin accumulation/distribution: cumulative close location value x volume"
    volume_kind = "tick_ok"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        return pd.DataFrame({"ad": (_clv(df) * df["volume"]).cumsum()}, index=df.index)


@register_indicator
class CMF(Indicator):
    id = "cmf"
    category = "volume"
    pack = "core"
    params_model = n_params(20)
    outputs: ClassVar[list[str]] = ["cmf"]
    reference = "Chaikin Money Flow: sum(CLV x volume, n) / sum(volume, n); zero volume gives 0"
    volume_kind = "tick_ok"

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        num = (_clv(df) * df["volume"]).rolling(n, min_periods=n).sum()
        den = df["volume"].rolling(n, min_periods=n).sum()
        return pd.DataFrame({"cmf": _math.safe_div(num, den, 0.0)}, index=df.index)


@register_indicator
class MFI(Indicator):
    id = "mfi"
    category = "volume"
    pack = "core"
    params_model = n_params(14)
    outputs: ClassVar[list[str]] = ["mfi"]
    reference = "Quong and Soudack: volume-weighted RSI on typical price; no outflow gives 100, none at all 50"
    volume_kind = "tick_ok"

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        tp = (df["high"] + df["low"] + df["close"]) / 3.0
        flow = tp * df["volume"]
        d = tp.diff()
        pos = flow.where(d > 0, 0.0).where(d.notna()).rolling(n, min_periods=n).sum()
        neg = flow.where(d < 0, 0.0).where(d.notna()).rolling(n, min_periods=n).sum()
        ratio = _math.safe_div(pos, neg, np.inf)
        mfi = 100.0 - 100.0 / (1.0 + ratio)
        mfi = mfi.where(~((pos == 0) & (neg == 0)), 50.0).where(pos.notna() & neg.notna())
        return pd.DataFrame({"mfi": mfi}, index=df.index)
