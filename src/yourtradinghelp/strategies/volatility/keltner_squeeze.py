"""Strategy 11: `keltner_squeeze@20` (spec 6.3)."""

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

MIN_SQUEEZE = 5
KC_ATR_N = 10
KC_MULT = 1.5
MAX_AGE = 50  # shortcut: the post-release state expires after this many bars (see spec 6.3 forgetting rule)


class KeltnerSqueezeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(20, ge=2)


@register
class KeltnerSqueeze(Strategy):
    """Bollinger bands inside the Keltner channel for 5+ bars, then a release: BUY when the close
    is above the band midline, SELL when below. Held until the opposite release or MAX_AGE bars."""

    id = "keltner_squeeze"
    family = "volatility"
    params_model = KeltnerSqueezeParams
    regime_affinity = {"TREND_UP": 0.8, "TREND_DOWN": 0.8, "RANGE": 0.4, "HIGH_VOL": 0.6}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "crypto", "commodity", "fx"}

    def warmup(self) -> int:
        return max(int(self.p.n), KC_ATR_N + 1) + MIN_SQUEEZE + MAX_AGE

    def required_features(self) -> list[FeatureSpec]:
        return [
            feature("bbands", alias="bb", n=self.p.n, k=2.0),
            feature("keltner", alias="kc", n=self.p.n, atr_n=KC_ATR_N, mult=KC_MULT),
        ]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        bb_u, bb_l, mid = df["bb.upper"], df["bb.lower"], df["bb.mid"]
        sq = ((bb_u < df["kc.upper"]) & (bb_l > df["kc.lower"])).to_numpy()
        run = np.zeros(len(sq))
        for i in range(len(sq)):
            run[i] = (run[i - 1] + 1.0 if i else 1.0) if sq[i] else 0.0
        run_s = pd.Series(run, index=df.index)
        released = (run_s.shift(1) >= MIN_SQUEEZE) & ~pd.Series(sq, index=df.index)
        mom = df["close"] - mid
        event = pd.Series(np.where(released, np.sign(mom), 0.0), index=df.index)
        state = state_from_events(event, max_age=MAX_AGE).to_numpy()
        length = latch(event, run_s.shift(1), MAX_AGE)
        conf = (length / 20.0).to_numpy()
        mom_l = latch(event, mom, MAX_AGE).to_numpy()
        action = np.where(state > 0, "BUY", "SELL")
        words = np.where(state > 0, "Squeeze released upward", "No upward squeeze release")
        reasons, ev = explain(
            "{w}: squeeze lasted {length:.0f} bars, momentum {mom:+.2f}",
            {"length": length.to_numpy(), "mom": mom_l},
            words,
        )
        return build_output(df.index, action, conf, reasons, ev, self.warmup())
