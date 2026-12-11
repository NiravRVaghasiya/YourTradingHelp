"""Strategy 8: `roc@20` (spec 6.3)."""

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

RANK_WINDOW = 252


class RocParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(20, ge=1)


@register
class RocMomentum(Strategy):
    """ROC > 0 and rising -> BUY; ROC < 0 and falling -> SELL; otherwise the state persists."""

    id = "roc"
    family = "momentum"
    params_model = RocParams
    regime_affinity = {"TREND_UP": 1.0, "TREND_DOWN": 0.8, "RANGE": 0.3, "HIGH_VOL": 0.5}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "crypto", "commodity", "fx"}

    def warmup(self) -> int:
        return int(self.p.n) + RANK_WINDOW

    def required_features(self) -> list[FeatureSpec]:
        return [feature("roc", alias="roc", n=self.p.n)]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        roc = df["roc.roc"]
        prev = roc.shift(1)
        event = pd.Series(
            np.where((roc > 0) & (roc > prev), 1.0, np.where((roc < 0) & (roc < prev), -1.0, 0.0)),
            index=df.index,
        )
        state = state_from_events(event).to_numpy()
        pct = (
            roc.rolling(RANK_WINDOW, min_periods=RANK_WINDOW).rank(pct=True).to_numpy()
        )  # percentile of ROC over one year
        conf = np.where(state > 0, pct, 1.0 - pct)
        action = np.where(state > 0, "BUY", "SELL")
        words = np.where(state > 0, "Momentum up", "Momentum down or flat")
        reasons, ev = explain(
            "{w}: ROC {roc:.2f} percent, one-year percentile {pct:.2f}",
            {"roc": roc.to_numpy(), "pct": pct},
            words,
        )
        return build_output(df.index, action, conf, reasons, ev, self.warmup())
