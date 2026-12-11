"""Strategy 5: `rsi_extreme@14_30_70` (spec 6.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from yourtradinghelp.features.base import FeatureSpec, feature
from yourtradinghelp.strategies.base import (
    Strategy,
    build_output,
    explain,
    latch,
    register,
    state_from_events,
)

TREND_N = 200


class RsiExtremeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(14, ge=2)
    lo: int = Field(30, ge=1, le=49)
    hi: int = Field(70, ge=51, le=99)

    @model_validator(mode="after")
    def _order(self) -> RsiExtremeParams:
        if self.lo >= self.hi:
            raise ValueError("lo must be below hi")
        return self


@register
class RsiExtreme(Strategy):
    """RSI below `lo` while close is above SMA200 -> BUY; RSI above `hi` -> SELL (state persists)."""

    id = "rsi_extreme"
    family = "meanrev"
    params_model = RsiExtremeParams
    regime_affinity = {"TREND_UP": 0.6, "TREND_DOWN": 0.2, "RANGE": 1.0, "HIGH_VOL": 0.4}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "crypto", "commodity", "fx"}

    def warmup(self) -> int:
        return max(int(self.p.n) + 1, TREND_N)

    def required_features(self) -> list[FeatureSpec]:
        return [feature("rsi", alias="rsi", n=self.p.n), feature("sma", alias="trend", n=TREND_N)]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        rsi, close, sma = (df[c].to_numpy() for c in ("rsi.rsi", "close", "trend.sma"))
        buy = (rsi < self.p.lo) & (close > sma)
        sell = rsi > self.p.hi
        event = pd.Series(np.where(buy, 1.0, np.where(sell, -1.0, 0.0)), index=df.index)
        state = state_from_events(event)
        dist = pd.Series(np.where(buy, self.p.lo - rsi, rsi - self.p.hi) / 20.0, index=df.index)
        conf = latch(event, dist).to_numpy()
        action = np.where(state.to_numpy() > 0, "BUY", "SELL")
        words = np.where(
            state.to_numpy() > 0, "Oversold pullback in an uptrend", "No oversold setup"
        )
        cols = {"rsi": rsi, "close": close, "sma_trend": sma}
        reasons, ev = explain(
            "{w}: RSI {rsi:.2f}, close {close:.2f}, SMA200 {sma_trend:.2f}", cols, words
        )
        return build_output(df.index, action, conf, reasons, ev, self.warmup())
