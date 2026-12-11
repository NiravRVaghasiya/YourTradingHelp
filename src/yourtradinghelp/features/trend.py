"""Core pack, trend indicators (spec 6.2.2 A): SMA, EMA, MACD, ADX/DI, Donchian, Supertrend, Aroon."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from yourtradinghelp.features import _math
from yourtradinghelp.features.base import Indicator, IndicatorContext, n_params, register_indicator


@register_indicator
class SMA(Indicator):
    id = "sma"
    category = "trend"
    pack = "core"
    params_model = n_params(20)
    outputs: ClassVar[list[str]] = ["sma"]
    reference = "Simple moving average of the close over n bars"

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = self.warmup()
        return pd.DataFrame({"sma": df["close"].rolling(n, min_periods=n).mean()}, index=df.index)


@register_indicator
class EMA(Indicator):
    id = "ema"
    category = "trend"
    pack = "core"
    params_model = n_params(20)
    outputs: ClassVar[list[str]] = ["ema"]
    reference = (
        "Exponential moving average, alpha 2/(n+1), seeded with the SMA of the first n closes"
    )

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        return pd.DataFrame(
            {"ema": _math.ema(df["close"].to_numpy(), self.warmup())}, index=df.index
        )


class MacdParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fast: int = Field(12, ge=1)
    slow: int = Field(26, ge=2)
    signal: int = Field(9, ge=1)

    @model_validator(mode="after")
    def _order(self) -> MacdParams:
        if self.fast >= self.slow:
            raise ValueError("fast must be smaller than slow")
        return self


@register_indicator
class MACD(Indicator):
    id = "macd"
    category = "trend"
    pack = "core"
    params_model = MacdParams
    outputs: ClassVar[list[str]] = ["macd", "signal", "hist"]
    reference = "Appel: EMA(fast) - EMA(slow), its EMA(signal) and the histogram"

    def warmup(self) -> int:
        return int(self.p.slow + self.p.signal - 1)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        c = df["close"].to_numpy()
        line = _math.ema(c, self.p.fast) - _math.ema(c, self.p.slow)
        sig = _math.ema(line, self.p.signal)
        return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig}, index=df.index)


@register_indicator
class ADX(Indicator):
    id = "adx"
    category = "trend"
    pack = "core"
    params_model = n_params(14)
    outputs: ClassVar[list[str]] = ["adx", "plus_di", "minus_di"]
    reference = "Wilder, New Concepts in Technical Trading Systems (1978)"

    def warmup(self) -> int:
        return 2 * int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        h, lo, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        up = np.full(len(c), np.nan)
        dn = np.full(len(c), np.nan)
        up[1:] = h[1:] - h[:-1]
        dn[1:] = lo[:-1] - lo[1:]
        plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
        minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
        plus_dm[0] = minus_dm[0] = np.nan
        tr = _math.wilder(_math.true_range(h, lo, c), n)
        pdi = 100 * _math.wilder(plus_dm, n) / tr
        mdi = 100 * _math.wilder(minus_dm, n) / tr
        denom = pdi + mdi
        dx = np.where(denom == 0, 0.0, 100 * np.abs(pdi - mdi) / np.where(denom == 0, 1, denom))
        dx = np.where(np.isnan(denom), np.nan, dx)
        return pd.DataFrame(
            {"adx": _math.wilder(dx, n), "plus_di": pdi, "minus_di": mdi}, index=df.index
        )


@register_indicator
class Donchian(Indicator):
    id = "donchian"
    category = "trend"
    pack = "core"
    params_model = n_params(20)
    outputs: ClassVar[list[str]] = ["upper", "lower", "mid"]
    reference = (
        "Donchian channel: highest high / lowest low of the last n bars, current bar included"
    )

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = self.warmup()
        up = df["high"].rolling(n, min_periods=n).max()
        lo = df["low"].rolling(n, min_periods=n).min()
        return pd.DataFrame({"upper": up, "lower": lo, "mid": (up + lo) / 2}, index=df.index)


class SupertrendParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(10, ge=1)
    mult: float = Field(3.0, gt=0)


@register_indicator
class Supertrend(Indicator):
    id = "supertrend"
    category = "trend"
    pack = "core"
    params_model = SupertrendParams
    outputs: ClassVar[list[str]] = ["supertrend", "direction"]
    reference = "Olivier Seban: ATR bands that flip with the close; direction +1 up, -1 down"

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n, m = int(self.p.n), float(self.p.mult)
        h, lo, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        atr = _math.atr_wilder(df, n)
        mid = (h + lo) / 2
        bu, bl = mid + m * atr, mid - m * atr
        st = np.full(len(c), np.nan)
        direction = np.full(len(c), np.nan)
        fu = np.full(len(c), np.nan)
        fl = np.full(len(c), np.nan)
        start = n  # first bar with a valid ATR
        if start < len(c):
            fu[start], fl[start] = bu[start], bl[start]
            d = 1.0 if c[start] > mid[start] else -1.0
            direction[start] = d
            st[start] = fl[start] if d > 0 else fu[start]
            for i in range(start + 1, len(c)):
                fu[i] = bu[i] if (bu[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
                fl[i] = bl[i] if (bl[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
                if direction[i - 1] < 0 and c[i] > fu[i]:
                    d = 1.0
                elif direction[i - 1] > 0 and c[i] < fl[i]:
                    d = -1.0
                else:
                    d = direction[i - 1]
                direction[i] = d
                st[i] = fl[i] if d > 0 else fu[i]
        return pd.DataFrame({"supertrend": st, "direction": direction}, index=df.index)


@register_indicator
class Aroon(Indicator):
    id = "aroon"
    category = "trend"
    pack = "core"
    params_model = n_params(25)
    outputs: ClassVar[list[str]] = ["aroon_up", "aroon_down", "aroon_osc"]
    reference = "Tushar Chande (1995); ties resolve to the most recent extreme"

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)

        def bars_since(w: np.ndarray, hi: bool) -> float:
            r = w[::-1]  # most recent first, so argmax/argmin pick the latest tie
            return float(np.argmax(r) if hi else np.argmin(r))

        win = n + 1
        hs = df["high"].rolling(win, min_periods=win).apply(lambda w: bars_since(w, True), raw=True)
        ls = df["low"].rolling(win, min_periods=win).apply(lambda w: bars_since(w, False), raw=True)
        up, dn = 100.0 * (n - hs) / n, 100.0 * (n - ls) / n
        return pd.DataFrame(
            {"aroon_up": up, "aroon_down": dn, "aroon_osc": up - dn}, index=df.index
        )
