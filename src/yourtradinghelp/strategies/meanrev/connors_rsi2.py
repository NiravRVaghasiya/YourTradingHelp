"""Strategy 16: `connors_rsi2@2_10_90` (spec 6.3)."""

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
EXIT_N = 5


class ConnorsParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(2, ge=2)
    lo: int = Field(10, ge=1, le=49)
    hi: int = Field(90, ge=51, le=99)

    @model_validator(mode="after")
    def _order(self) -> ConnorsParams:
        if self.lo >= self.hi:
            raise ValueError("lo must be below hi")
        return self


@register
class ConnorsRsi2(Strategy):
    """RSI(2) below `lo` with the close above SMA200 -> BUY; the position ends when the close is
    above SMA5 or RSI(2) is above `hi` (SELL)."""

    id = "connors_rsi2"
    family = "meanrev"
    params_model = ConnorsParams
    regime_affinity = {"TREND_UP": 0.8, "TREND_DOWN": 0.1, "RANGE": 1.0, "HIGH_VOL": 0.4}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "crypto", "commodity", "fx"}

    def warmup(self) -> int:
        return TREND_N

    def required_features(self) -> list[FeatureSpec]:
        return [
            feature("rsi", alias="rsi", n=self.p.n),
            feature("sma", alias="trend", n=TREND_N),
            feature("sma", alias="exit", n=EXIT_N),
        ]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        rsi, close, sma, ex = (
            df[c].to_numpy() for c in ("rsi.rsi", "close", "trend.sma", "exit.sma")
        )
        buy = (rsi < self.p.lo) & (close > sma)
        sell = (close > ex) | (rsi > self.p.hi)
        event = pd.Series(np.where(buy, 1.0, np.where(sell, -1.0, 0.0)), index=df.index)
        state = state_from_events(event).to_numpy()
        dist = pd.Series((self.p.lo - rsi) / self.p.lo, index=df.index)
        conf = latch(event, dist).to_numpy()
        action = np.where(state > 0, "BUY", "SELL")
        words = np.where(state > 0, "Short-term oversold in an uptrend", "No oversold setup")
        reasons, ev = explain(
            "{w}: RSI {rsi:.2f}, close {close:.2f}, SMA200 {sma:.2f}, SMA5 {ex:.2f}",
            {"rsi": rsi, "close": close, "sma": sma, "ex": ex},
            words,
        )
        return build_output(df.index, action, conf, reasons, ev, self.warmup())
