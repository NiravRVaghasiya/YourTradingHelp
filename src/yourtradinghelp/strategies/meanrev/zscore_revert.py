"""Strategy 7: `zscore_revert@20` (spec 6.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.features.base import FeatureSpec, feature
from yourtradinghelp.strategies.base import Strategy, build_output, explain, register

ENTRY, EXIT = 2.0, 0.5


class ZscoreParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(20, ge=2)


@register
class ZscoreRevert(Strategy):
    """z < -2 -> BUY (long); z > 2 -> SELL (flat); a long exits (SELL) when |z| < 0.5.

    shortcut: `lookback: auto` (half-life from the OU fit, spec 6.2.2 E) arrives with the
    statistical pack; the lookback is a fixed parameter here.
    """

    id = "zscore_revert"
    family = "meanrev"
    params_model = ZscoreParams
    regime_affinity = {"TREND_UP": 0.3, "TREND_DOWN": 0.3, "RANGE": 1.0, "HIGH_VOL": 0.4}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "crypto", "commodity", "fx"}

    def warmup(self) -> int:
        return int(self.p.n) + 60  # a long is closed by |z| < 0.5, which resets the state quickly

    def required_features(self) -> list[FeatureSpec]:
        return [feature("zscore", alias="z", n=self.p.n)]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        z = df["z.zscore"].to_numpy()
        long_ = np.zeros(len(z), dtype=bool)
        st = False
        for i, v in enumerate(z):
            if not np.isnan(v):
                if v < -ENTRY:
                    st = True
                elif v > ENTRY or abs(v) < EXIT:
                    st = False
            long_[i] = st
        conf = np.minimum(1.0, np.abs(z) / 3.0)
        action = np.where(long_, "BUY", "SELL")
        words = np.where(long_, "Long the dip", "Flat")
        reasons, ev = explain(
            "{w}: z-score {z:.2f}, close {close:.2f}",
            {"z": z, "close": df["close"].to_numpy()},
            words,
        )
        return build_output(df.index, action, conf, reasons, ev, self.warmup())
