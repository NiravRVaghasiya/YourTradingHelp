"""Strategy 4: `supertrend@10_3` (spec 6.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.features.base import FeatureSpec, feature
from yourtradinghelp.strategies.base import Strategy, build_output, explain, register

ADX_N = 14


class SupertrendParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(10, ge=1)
    mult: float = Field(3.0, gt=0)


@register
class SupertrendStrategy(Strategy):
    """BUY while the Supertrend direction is up, SELL while it is down (the flip sets the state)."""

    id = "supertrend"
    family = "trend"
    params_model = SupertrendParams
    regime_affinity = {"TREND_UP": 1.0, "TREND_DOWN": 1.0, "RANGE": 0.2, "HIGH_VOL": 0.5}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "fx", "crypto", "commodity"}

    def warmup(self) -> int:
        return max(int(self.p.n) + 1, 2 * ADX_N)

    def required_features(self) -> list[FeatureSpec]:
        return [
            feature("supertrend", alias="st", n=self.p.n, mult=self.p.mult),
            feature("adx", alias="adx", n=ADX_N),
        ]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df["st.direction"].to_numpy()
        adx = df["adx.adx"].to_numpy()
        conf = 0.6 + 0.4 * adx / 50.0
        action = np.where(d > 0, "BUY", "SELL")
        cols = {
            "direction": d,
            "close": df["close"].to_numpy(),
            "line": df["st.supertrend"].to_numpy(),
            "adx": adx,
        }
        reasons, ev = explain(
            "Supertrend direction {direction:+.0f}: close {close:.2f}, line {line:.2f}, ADX {adx:.2f}",
            cols,
        )
        return build_output(df.index, action, conf, reasons, ev, self.warmup())
