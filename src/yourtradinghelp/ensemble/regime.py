"""Rule-based regime detector (spec 6.4), deterministic and causal.

| condition, checked in order                                        | regime     |
| Yang-Zhang vol(20) in the top 20% of the trailing 252 bars, or     | HIGH_VOL   |
|   (when given) VIX / VIX3M > 1                                     |            |
| (ADX14 > 25 or Choppiness14 < 38.2) and close > SMA50              | TREND_UP   |
| (ADX14 > 25 or Choppiness14 < 38.2) and close < SMA50              | TREND_DOWN |
| otherwise                                                          | RANGE      |

Bars without enough history for a condition fail that condition (missing values compare
false), so the first bars read RANGE. The label at bar t uses rows <= t only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from yourtradinghelp.core.enums import Regime
from yourtradinghelp.features.base import feature
from yourtradinghelp.features.pipeline import FeatureStore

TOP_SHARE = 0.8  # percent rank of the current vol among the trailing 252 bars
ADX_MIN, CHOP_MAX = 25.0, 38.2
SPECS = [
    feature("yang_zhang", alias="yz", n=20),
    feature("adx", alias="adx", n=14),
    feature("choppiness", alias="chop", n=14),
    feature("sma", alias="sma50", n=50),
]
REGIMES: tuple[Regime, ...] = ("TREND_UP", "TREND_DOWN", "RANGE", "HIGH_VOL")


def detect_regime(bars: pd.DataFrame, vix_ratio: pd.Series | None = None) -> pd.Series:
    """Regime label per bar. `vix_ratio` (VIX / VIX3M) is used only when supplied (US equities
    with context data on); it must already respect its publication lag."""
    f = FeatureStore(bars).frame(SPECS)
    vol_rank = f["yz.vol"].rolling(252, min_periods=252).rank(pct=True)
    high_vol = (vol_rank >= TOP_SHARE).to_numpy()
    if vix_ratio is not None:
        high_vol = high_vol | (vix_ratio.reindex(bars.index).ffill() > 1.0).to_numpy()
    trending = ((f["adx.adx"] > ADX_MIN) | (f["chop.chop"] < CHOP_MAX)).to_numpy()
    above = (f["close"] > f["sma50.sma"]).to_numpy()
    below = (f["close"] < f["sma50.sma"]).to_numpy()
    out = np.where(
        high_vol,
        "HIGH_VOL",
        np.where(trending & above, "TREND_UP", np.where(trending & below, "TREND_DOWN", "RANGE")),
    )
    return pd.Series(out, index=bars.index, name="regime")
