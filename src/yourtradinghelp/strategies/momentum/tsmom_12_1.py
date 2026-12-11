"""Strategy 9: `tsmom_12_1` (spec 6.3). Rebalances monthly."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from yourtradinghelp.features.base import FeatureSpec, feature
from yourtradinghelp.strategies.base import Strategy, build_output, explain, latch, register


class TsmomParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


@register
class Tsmom121(Strategy):
    """Twelve-month return excluding the last month > 0 -> BUY, else SELL, decided on the first
    bar of each calendar month and held until the next one (monthly rebalance, no ATR target)."""

    id = "tsmom_12_1"
    family = "momentum"
    params_model = TsmomParams
    regime_affinity = {"TREND_UP": 1.0, "TREND_DOWN": 0.8, "RANGE": 0.3, "HIGH_VOL": 0.5}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "crypto", "commodity", "fx"}
    holds_by_rule = True

    def warmup(self) -> int:
        return (
            253 + 31
        )  # indicator + one rebalance; the monthly state is a pure function of the last rebalance bar

    def required_features(self) -> list[FeatureSpec]:
        return [feature("tsmom", alias="ts", lookback=252)]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        mom, vol, score = (df[f"ts.{c}"] for c in ("mom", "vol", "score"))
        month = pd.Series(pd.DatetimeIndex(df.index).month, index=df.index)
        rebalance = (month != month.shift(1)) & month.shift(1).notna()
        sig = (
            pd.Series(np.where(mom > 0, 1.0, -1.0), index=df.index)
            .where(rebalance)
            .ffill()
            .fillna(-1.0)
        )
        reb = rebalance.astype(float)
        conf = latch(reb, score.abs()).to_numpy()
        mom_pct = latch(reb, mom * 100.0).to_numpy()
        vol_pct = latch(reb, vol * 100.0).to_numpy()
        action = np.where(sig.to_numpy() > 0, "BUY", "SELL")
        reasons, ev = explain(
            "Monthly rebalance: momentum excluding last month {mom_pct:+.2f} percent, volatility {vol_pct:.2f} percent",
            {"mom_pct": mom_pct, "vol_pct": vol_pct},
        )
        return build_output(df.index, action, conf, reasons, ev, self.warmup())
