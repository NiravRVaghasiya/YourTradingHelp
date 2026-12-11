"""Strategy 19: `high52@0.95_0.75` (spec 6.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from yourtradinghelp.features.base import FeatureSpec, feature
from yourtradinghelp.strategies.base import (
    Strategy,
    build_output,
    explain,
    register,
    state_from_events,
)

N52 = 252
RS_N = 63  # the RS line is rising when the stock beat its benchmark over 63 bars (rs_sector)


class High52Params(BaseModel):
    model_config = ConfigDict(extra="forbid")
    near: float = Field(0.95, gt=0.5, lt=1.0)
    far: float = Field(0.75, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _order(self) -> High52Params:
        if self.far >= self.near:
            raise ValueError("far must be below near")
        return self


@register
class High52(Strategy):
    """Close within 5% of the 52-week high with a rising relative-strength line (the stock beat its
    benchmark, the sector ETF else SPY, over 63 bars: `rs_sector`) -> BUY; more than 25% below
    the high -> SELL. In between the last state persists. Without a benchmark it never buys."""

    id = "high52"
    family = "momentum"
    params_model = High52Params
    regime_affinity = {"TREND_UP": 1.0, "TREND_DOWN": 0.2, "RANGE": 0.3, "HIGH_VOL": 0.5}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "crypto", "commodity"}
    needs_context = True  # the benchmark (Week 8: was a 63-bar rate-of-change proxy)

    def warmup(self) -> int:
        return N52 + RS_N

    def required_features(self) -> list[FeatureSpec]:
        return [
            feature("dist_52w_high", alias="h", n=N52),
            feature("rs_sector", alias="rs", n=RS_N),
        ]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        ratio = (1.0 + df["h.dist"]).to_numpy()  # close / 52-week high
        rs = df["rs.rs_ret"].to_numpy()
        buy = (ratio >= self.p.near) & (np.nan_to_num(rs, nan=-1.0) > 0)
        sell = ratio < self.p.far
        event = pd.Series(np.where(buy, 1.0, np.where(sell, -1.0, 0.0)), index=df.index)
        state = state_from_events(event, max_age=N52).to_numpy()
        action = np.where(state > 0, "BUY", "SELL")
        words = np.where(state > 0, "Near the yearly high", "Not near the yearly high")
        reasons, ev = explain(
            "{w}: close is {ratio:.2f} of the high, three-month return against the benchmark {rs:.2f}",
            {"ratio": ratio, "rs": np.nan_to_num(rs, nan=0.0)},
            words,
        )
        return build_output(df.index, action, np.clip(ratio, 0.0, 1.0), reasons, ev, self.warmup())
