"""Strategy 17: `fisher_reversal@10` (spec 6.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.features.base import FeatureSpec, feature
from yourtradinghelp.strategies.base import (
    Strategy,
    build_output,
    explain,
    register,
    state_from_events,
)

LEVEL = 1.5
EXPIRY = 60  # bars after which a reversal no longer counts (the state forgets its start)


class FisherParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(10, ge=2)


@register
class FisherReversal(Strategy):
    """Fisher Transform crossing back above -1.5 -> BUY; crossing back below +1.5 -> SELL."""

    id = "fisher_reversal"
    family = "meanrev"
    params_model = FisherParams
    regime_affinity = {"TREND_UP": 0.4, "TREND_DOWN": 0.4, "RANGE": 1.0, "HIGH_VOL": 0.5}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "fx", "crypto", "commodity"}

    def warmup(self) -> int:
        return int(self.p.n) + 30  # the Fisher recursion forgets its zero start geometrically

    def required_features(self) -> list[FeatureSpec]:
        return [feature("fisher", alias="f", n=self.p.n)]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        fish = df["f.fisher"]
        prev = fish.shift(1)
        buy = (prev < -LEVEL) & (fish >= -LEVEL)
        sell = (prev > LEVEL) & (fish <= LEVEL)
        event = pd.Series(np.where(buy, 1.0, np.where(sell, -1.0, 0.0)), index=df.index)
        state = state_from_events(event, max_age=EXPIRY).to_numpy()
        f = fish.to_numpy()
        action = np.where(state > 0, "BUY", "SELL")
        words = np.where(state > 0, "Long after a reversal from oversold", "No reversal")
        reasons, ev = explain("{w}: Fisher {f:.2f}", {"f": f}, words)
        return build_output(df.index, action, np.abs(f) / 3.0, reasons, ev, self.warmup())
