"""Strategy 15: `kama_er@10_2_30` (spec 6.3)."""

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

MIN_ER = 0.3


class KamaErParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(10, ge=2)
    fast: int = Field(2, ge=1)
    slow: int = Field(30, ge=2)


@register
class KamaEr(Strategy):
    """Close above a rising KAMA with Efficiency Ratio above 0.3 -> BUY; close below a falling
    KAMA -> SELL; otherwise the last state persists."""

    id = "kama_er"
    family = "trend"
    params_model = KamaErParams
    regime_affinity = {"TREND_UP": 1.0, "TREND_DOWN": 1.0, "RANGE": 0.1, "HIGH_VOL": 0.5}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "fx", "crypto", "commodity"}

    def warmup(self) -> int:
        return int(self.p.n) + int(self.p.slow) + 10

    def required_features(self) -> list[FeatureSpec]:
        return [feature("kama", alias="k", n=self.p.n, fast=self.p.fast, slow=self.p.slow)]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        close, kama, er = (df[c].to_numpy() for c in ("close", "k.kama", "k.er"))
        prev = df["k.kama"].shift(1).to_numpy()
        buy = (close > kama) & (kama > prev) & (er > MIN_ER)
        sell = (close < kama) & (kama < prev)
        event = pd.Series(np.where(buy, 1.0, np.where(sell, -1.0, 0.0)), index=df.index)
        state = state_from_events(event, max_age=int(self.p.slow) * 4).to_numpy()
        action = np.where(state > 0, "BUY", "SELL")
        words = np.where(state > 0, "Long", "Flat")
        reasons, ev = explain(
            "{w} state; close {close:.2f}, KAMA {kama:.2f}, efficiency ratio {er:.2f}",
            {"close": close, "kama": kama, "er": er},
            words,
        )
        return build_output(df.index, action, er, reasons, ev, self.warmup())
