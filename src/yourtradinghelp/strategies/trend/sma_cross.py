"""Strategy 1: `sma_cross@20_50` (spec 6.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from yourtradinghelp.features.base import FeatureSpec, feature
from yourtradinghelp.strategies.base import Strategy, build_output, register, state_from_events


class SmaCrossParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fast: int = Field(20, ge=1)
    slow: int = Field(50, ge=2)

    @model_validator(mode="after")
    def _order(self) -> SmaCrossParams:
        if self.fast >= self.slow:
            raise ValueError("fast must be smaller than slow")
        return self


@register
class SmaCross(Strategy):
    """BUY when the fast SMA is above the slow SMA (a cross up sets the state), SELL below.

    The state persists until the opposite cross; ties keep the last state. Before the first
    non-tie bar the state is SELL (flat).
    """

    id = "sma_cross"
    family = "trend"
    params_model = SmaCrossParams
    regime_affinity = {"TREND_UP": 1.0, "TREND_DOWN": 1.0, "RANGE": 0.2, "HIGH_VOL": 0.5}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "fx", "crypto", "commodity"}

    def warmup(self) -> int:
        return int(self.p.slow)

    def required_features(self) -> list[FeatureSpec]:
        return [
            feature("sma", alias="fast", n=self.p.fast),
            feature("sma", alias="slow", n=self.p.slow),
        ]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        f, s = df["fast.sma"], df["slow.sma"]
        state = state_from_events(pd.Series(np.sign((f - s).to_numpy()), index=df.index))
        spread = (f / s - 1.0).to_numpy()
        conf = np.minimum(1.0, np.abs(spread) / 0.05)
        action = np.where(state.to_numpy() > 0, "BUY", "SELL")
        reasons, evidence = [], []
        for fv, sv, sp in zip(f.to_numpy(), s.to_numpy(), spread, strict=True):
            rel = "above" if fv > sv else "below" if fv < sv else "equal to"
            reasons.append(
                f"SMA{self.p.fast}={fv:.2f} {rel} SMA{self.p.slow}={sv:.2f} (spread {sp * 100:+.2f}%)"
            )
            evidence.append(
                {"sma_fast": float(fv), "sma_slow": float(sv), "spread_pct": float(sp * 100)}
            )
        return build_output(df.index, action, conf, reasons, evidence, self.warmup())
