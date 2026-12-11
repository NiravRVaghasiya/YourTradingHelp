"""Strategy 18: `avwap_reclaim` (spec 6.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from yourtradinghelp.features.base import FeatureSpec, feature
from yourtradinghelp.strategies.base import (
    Strategy,
    build_output,
    explain,
    latch,
    register,
    state_from_events,
)

RVOL_MIN = 1.5
EXPIRY = 60


class AvwapReclaimParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


@register
class AvwapReclaim(Strategy):
    """Close crosses above the nearest anchored VWAP (anchored at the last confirmed swing low
    or at the 52-week high) on relative volume above 1.5 -> BUY; crossing below -> SELL."""

    id = "avwap_reclaim"
    family = "volume"
    params_model = AvwapReclaimParams
    regime_affinity = {"TREND_UP": 0.8, "TREND_DOWN": 0.5, "RANGE": 0.6, "HIGH_VOL": 0.5}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "crypto", "commodity"}

    def warmup(self) -> int:
        return 252 + 6

    def required_features(self) -> list[FeatureSpec]:
        return [feature("anchored_vwap", alias="av"), feature("rvol", alias="rv", n=20)]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]
        a, b = df["av.swing_low"], df["av.high52"]
        near = a.where((close - a).abs() <= (close - b).abs(), b)  # nearest of the two anchors
        near = near.where(a.notna() | b.notna()).fillna(a).fillna(b)
        rvol = df["rv.rvol"]
        up = (close.shift(1) <= near.shift(1)) & (close > near) & (rvol > RVOL_MIN)
        dn = (close.shift(1) >= near.shift(1)) & (close < near) & (rvol > RVOL_MIN)
        event = pd.Series(np.where(up, 1.0, np.where(dn, -1.0, 0.0)), index=df.index)
        state = state_from_events(event, max_age=EXPIRY).to_numpy()
        conf = latch(event, (rvol / 3.0).clip(upper=1.0), max_age=EXPIRY).to_numpy()
        action = np.where(state > 0, "BUY", "SELL")
        words = np.where(state > 0, "Reclaimed the anchored VWAP", "No reclaim")
        reasons, ev = explain(
            "{w}: close {close:.2f}, nearest anchored VWAP {near:.2f}, relative volume {rvol:.2f}",
            {"close": close.to_numpy(), "near": near.to_numpy(), "rvol": rvol.to_numpy()},
            words,
        )
        return build_output(df.index, action, conf, reasons, ev, self.warmup())
