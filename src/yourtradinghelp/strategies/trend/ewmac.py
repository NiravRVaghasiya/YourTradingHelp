"""Strategy 14: `ewmac@carver` (spec 6.3)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from yourtradinghelp.features.base import FeatureSpec, feature
from yourtradinghelp.strategies.base import (
    Strategy,
    build_output,
    explain,
    register,
    state_from_events,
)

SPEEDS = ((8, 32), (16, 64), (32, 128), (64, 256))
# Carver's published scalars: they bring each speed's average absolute forecast to about 10
# when the raw forecast is (fast EMA - slow EMA) / (price * daily volatility).
SCALARS = (5.95, 4.10, 2.79, 1.91)
CAP = 20.0
VOL_N = 25
ENTRY = 5.0


class EwmacParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    variant: Literal["carver"] = "carver"


@register
class Ewmac(Strategy):
    """Four EWMAC speeds, each divided by price volatility, scaled to an average absolute value
    of 10 and capped at +-20; the mean is the forecast. BUY above +entry, SELL below -entry, the
    last state persists in between. `key` is `ewmac@5` (the registry also takes `ewmac@carver`)."""

    id = "ewmac"
    family = "trend"
    params_model = EwmacParams
    regime_affinity = {"TREND_UP": 1.0, "TREND_DOWN": 1.0, "RANGE": 0.2, "HIGH_VOL": 0.5}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "fx", "crypto", "commodity"}

    def warmup(self) -> int:
        return SPEEDS[-1][1] + VOL_N + 1

    def required_features(self) -> list[FeatureSpec]:
        out = [feature("realized_vol", alias="vol", n=VOL_N, periods=1)]
        for f, s in SPEEDS:
            out += [feature("ema", alias=f"f{f}", n=f), feature("ema", alias=f"s{s}", n=s)]
        return out

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"].to_numpy()
        daily_sd = df["vol.rv"].to_numpy()  # periods=1: std of daily log returns
        parts = []
        for (f, s), k in zip(SPEEDS, SCALARS, strict=True):
            raw = (df[f"f{f}.ema"] - df[f"s{s}.ema"]).to_numpy() / (close * daily_sd)
            parts.append(np.clip(raw * k, -CAP, CAP))
        fc = np.clip(np.mean(parts, axis=0), -CAP, CAP)
        event = pd.Series(
            np.where(fc > ENTRY, 1.0, np.where(fc < -ENTRY, -1.0, 0.0)),
            index=df.index,
        )
        event[np.isnan(fc)] = 0.0
        state = state_from_events(event, max_age=SPEEDS[-1][1]).to_numpy()
        action = np.where(state > 0, "BUY", "SELL")
        words = np.where(state > 0, "Long", "Flat")
        reasons, ev = explain(
            "{w} state; combined forecast {fc:.2f} (capped at the maximum), close {close:.2f}",
            {"fc": fc, "close": close},
            words,
        )
        return build_output(df.index, action, np.abs(fc) / CAP, reasons, ev, self.warmup())
