"""Strategy 2: `macd_cross@12_26_9` (spec 6.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from yourtradinghelp.features.base import FeatureSpec, feature
from yourtradinghelp.strategies.base import Strategy, build_output, register, state_from_events

ATR_N = 14


class MacdCrossParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fast: int = Field(12, ge=1)
    slow: int = Field(26, ge=2)
    signal: int = Field(9, ge=1)

    @model_validator(mode="after")
    def _order(self) -> MacdCrossParams:
        if self.fast >= self.slow:
            raise ValueError("fast must be smaller than slow")
        return self


@register
class MacdCross(Strategy):
    """BUY while the MACD line is above its signal line, SELL while below (state persists)."""

    id = "macd_cross"
    family = "trend"
    params_model = MacdCrossParams
    regime_affinity = {"TREND_UP": 1.0, "TREND_DOWN": 1.0, "RANGE": 0.2, "HIGH_VOL": 0.5}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "fx", "crypto", "commodity"}

    def warmup(self) -> int:
        return max(int(self.p.slow + self.p.signal - 1), ATR_N + 1)

    def required_features(self) -> list[FeatureSpec]:
        return [
            feature("macd", alias="macd", fast=self.p.fast, slow=self.p.slow, signal=self.p.signal),
            feature("atr", alias="atr", n=ATR_N),
        ]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        m, s, h, atr = (
            df[c].to_numpy() for c in ("macd.macd", "macd.signal", "macd.hist", "atr.atr")
        )
        state = state_from_events(pd.Series(np.sign(h), index=df.index))
        conf = (
            np.abs(h) / atr
        )  # histogram magnitude in ATR units, clipped to [0, 1] by build_output
        action = np.where(state.to_numpy() > 0, "BUY", "SELL")
        reasons, evidence = [], []
        for mv, sv, hv, av in zip(m, s, h, atr, strict=True):
            rel = "above" if hv > 0 else "below" if hv < 0 else "equal to"
            reasons.append(f"MACD {mv:.3f} {rel} signal {sv:.3f} (histogram {hv:+.3f})")
            evidence.append(
                {"macd": float(mv), "signal": float(sv), "hist": float(hv), "atr": float(av)}
            )
        return build_output(df.index, action, conf, reasons, evidence, self.warmup())
