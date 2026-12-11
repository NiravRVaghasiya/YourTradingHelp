"""Strategy 20: `trend_template` (spec 6.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from yourtradinghelp.features.base import FeatureSpec, feature
from yourtradinghelp.strategies.base import Strategy, build_output, explain, register

N52 = 252
RS_WINDOW = 126
RS_MIN = 0.70  # percentile of the return against the benchmark within its own past year
RULES = 7


class TrendTemplateParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


@register
class TrendTemplate(Strategy):
    """Minervini trend template: close > SMA50 > SMA150 > SMA200, SMA200 rising for 21 bars, at
    least 30% above the 52-week low, within 25% of the 52-week high, relative strength rank of 70
    or more: the 126-bar return against the benchmark (`rs_sector`) is above 0 and in the top 30%
    of its own past year. All seven rules pass -> BUY, any rule fails -> SELL. Without a
    benchmark the RS rule fails, so it never buys. Confidence is the share passed."""

    id = "trend_template"
    family = "momentum"
    params_model = TrendTemplateParams
    regime_affinity = {"TREND_UP": 1.0, "TREND_DOWN": 0.1, "RANGE": 0.2, "HIGH_VOL": 0.4}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "crypto", "commodity"}
    needs_context = True  # the benchmark (Week 8: was the stock's own rate of change)

    def warmup(self) -> int:
        return N52 + RS_WINDOW

    def required_features(self) -> list[FeatureSpec]:
        return [
            feature("sma", alias="s50", n=50),
            feature("sma", alias="s150", n=150),
            feature("sma", alias="s200", n=200),
            feature("rs_sector", alias="rs", n=RS_WINDOW),
        ]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        c = df["close"]
        s50, s150, s200 = df["s50.sma"], df["s150.sma"], df["s200.sma"]
        lo52 = df["low"].rolling(N52, min_periods=N52).min()
        hi52 = df["high"].rolling(N52, min_periods=N52).max()
        rel = df["rs.rs_ret"]
        rank = rel.rolling(N52, min_periods=N52).rank(pct=True)
        rules = pd.concat(
            [
                (c > s50) & (s50 > s150) & (s150 > s200),
                s200 > s200.shift(21),
                c >= 1.3 * lo52,
                c >= 0.75 * hi52,
                (rank >= RS_MIN) & (rel > 0),
                c > s200,
                s50 > s200,
            ],
            axis=1,
        ).fillna(False)
        passed = rules.sum(axis=1).to_numpy().astype(float)
        action = np.where(passed >= RULES, "BUY", "SELL")
        words = np.where(passed >= RULES, "All rules pass", "A rule fails")
        reasons, ev = explain(
            "{w}: {passed:.0f} of the rules pass, close {close:.2f}, SMA200 {s200:.2f}",
            {"passed": passed, "close": c.to_numpy(), "s200": s200.to_numpy()},
            words,
        )
        return build_output(df.index, action, passed / RULES, reasons, ev, self.warmup())
