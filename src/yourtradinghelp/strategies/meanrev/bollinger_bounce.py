"""Strategy 6: `bollinger_bounce@20_2` (spec 6.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.features.base import FeatureSpec, feature
from yourtradinghelp.strategies.base import (
    Strategy,
    build_output,
    explain,
    latch,
    register,
    state_from_events,
)

MAX_AGE = (
    50  # shortcut: a bounce signal expires after this many bars so the state forgets its start
)
OVERSHOOT_SCALE = 0.25  # %B overshoot that gives full confidence


class BollingerBounceParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(20, ge=2)
    k: float = Field(2.0, gt=0)


@register
class BollingerBounce(Strategy):
    """Close below the lower band, then back inside -> BUY; mirror above the upper band -> SELL."""

    id = "bollinger_bounce"
    family = "meanrev"
    params_model = BollingerBounceParams
    regime_affinity = {"TREND_UP": 0.3, "TREND_DOWN": 0.3, "RANGE": 1.0, "HIGH_VOL": 0.4}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "crypto", "commodity", "fx"}

    def warmup(self) -> int:
        return int(self.p.n) + 1 + MAX_AGE

    def required_features(self) -> list[FeatureSpec]:
        return [feature("bbands", alias="bb", n=self.p.n, k=self.p.k)]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        c = df["close"]
        lo, up, pb = df["bb.lower"], df["bb.upper"], df["bb.pct_b"]
        was_below = (c.shift(1) < lo.shift(1)) & (c >= lo)
        was_above = (c.shift(1) > up.shift(1)) & (c <= up)
        event = pd.Series(np.where(was_below, 1.0, np.where(was_above, -1.0, 0.0)), index=df.index)
        state = state_from_events(event, max_age=MAX_AGE)
        overshoot = np.abs(pb.shift(1).where(was_below | was_above) - np.where(was_below, 0.0, 1.0))
        conf = latch(
            event, pd.Series(overshoot / OVERSHOOT_SCALE, index=df.index), MAX_AGE
        ).to_numpy()
        action = np.where(state.to_numpy() > 0, "BUY", "SELL")
        words = np.where(state.to_numpy() > 0, "Bounce off the lower band", "No bounce setup")
        cols = {
            "close": c.to_numpy(),
            "lower": lo.to_numpy(),
            "upper": up.to_numpy(),
            "pct_b": pb.to_numpy(),
        }
        reasons, ev = explain(
            "{w}: close {close:.2f}, bands {lower:.2f} to {upper:.2f}, percent B {pct_b:.2f}",
            cols,
            words,
        )
        return build_output(df.index, action, conf, reasons, ev, self.warmup())
