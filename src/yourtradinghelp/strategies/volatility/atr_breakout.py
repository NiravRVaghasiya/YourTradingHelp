"""Strategy 10: `atr_breakout@14_2` (spec 6.3)."""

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
    50  # shortcut: a breakout state expires after this many bars so it cannot pin a start offset
)


class AtrBreakoutParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(14, ge=1)
    k: float = Field(2.0, gt=0)


@register
class AtrBreakout(Strategy):
    """Close > previous close + k x ATR -> BUY; close < previous close - k x ATR -> SELL.

    The ATR is the value known at the previous bar, so the breakout bar's own range does not
    widen the threshold. A state lasts until the opposite breakout or MAX_AGE bars.
    """

    id = "atr_breakout"
    family = "volatility"
    params_model = AtrBreakoutParams
    regime_affinity = {"TREND_UP": 0.8, "TREND_DOWN": 0.8, "RANGE": 0.3, "HIGH_VOL": 1.0}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "crypto", "commodity", "fx"}

    def warmup(self) -> int:
        return int(self.p.n) + 2 + MAX_AGE

    def required_features(self) -> list[FeatureSpec]:
        return [feature("atr", alias="atr", n=self.p.n)]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        c = df["close"]
        atr_prev = df["atr.atr"].shift(1)
        move = c - c.shift(1)
        up, dn = move > self.p.k * atr_prev, move < -self.p.k * atr_prev
        event = pd.Series(np.where(up, 1.0, np.where(dn, -1.0, 0.0)), index=df.index)
        state = state_from_events(event, max_age=MAX_AGE).to_numpy()
        conf = latch(event, (move.abs() / (3.0 * atr_prev)), MAX_AGE).to_numpy()
        move_l = latch(event, move, MAX_AGE).to_numpy()
        atr_l = latch(event, atr_prev, MAX_AGE).to_numpy()
        action = np.where(state > 0, "BUY", "SELL")
        words = np.where(state > 0, "Upside breakout", "No upside breakout")
        reasons, ev = explain(
            "{w}: last breakout move {move:+.2f} against ATR {atr:.2f}",
            {"move": move_l, "atr": atr_l},
            words,
        )
        return build_output(df.index, action, conf, reasons, ev, self.warmup())
