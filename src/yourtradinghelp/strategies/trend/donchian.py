"""Strategy 3: `donchian@20` (spec 6.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.features.base import FeatureSpec, feature
from yourtradinghelp.strategies.base import Strategy, build_output, register, state_from_events

ATR_N = 14


class DonchianParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(20, ge=2)  # entry channel; the exit channel is n // 2 (20 -> 10 as in the spec)


@register
class Donchian(Strategy):
    """Close above the previous n-bar high (current bar excluded) -> BUY; close below the
    previous n//2-bar low -> SELL. The last trigger persists; before any trigger the state is
    SELL (flat), so signals from different start offsets agree once a trigger has occurred.
    """

    id = "donchian"
    family = "trend"
    params_model = DonchianParams
    regime_affinity = {"TREND_UP": 1.0, "TREND_DOWN": 1.0, "RANGE": 0.2, "HIGH_VOL": 0.6}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "fx", "crypto", "commodity"}

    @property
    def exit_n(self) -> int:
        return max(1, int(self.p.n) // 2)

    def warmup(self) -> int:
        return max(int(self.p.n) + 1, ATR_N + 1)

    def required_features(self) -> list[FeatureSpec]:
        return [
            feature("donchian", alias="entry", n=self.p.n),
            feature("donchian", alias="exit", n=self.exit_n),
            feature("atr", alias="atr", n=ATR_N),
        ]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"].to_numpy()
        up = df["entry.upper"].shift(1).to_numpy()  # previous n bars, current excluded
        lo = df["exit.lower"].shift(1).to_numpy()
        atr = df["atr.atr"].to_numpy()
        event = np.where(close > up, 1.0, np.where(close < lo, -1.0, 0.0))
        event = np.where(np.isnan(up) | np.isnan(lo), 0.0, event)
        state = state_from_events(pd.Series(event, index=df.index)).to_numpy()
        dist = np.where(state > 0, close - up, lo - close) / atr  # breakout distance in ATR units
        action = np.where(state > 0, "BUY", "SELL")
        reasons, evidence = [], []
        for st, c, u, lw, a in zip(state, close, up, lo, atr, strict=True):
            side = "Long" if st > 0 else "Flat"
            reasons.append(
                f"{side} state; close {c:.2f}, prior channel high {u:.2f}, exit low {lw:.2f}"
            )
            evidence.append(
                {
                    "close": float(c),
                    "channel_high": float(u),
                    "exit_low": float(lw),
                    "atr": float(a),
                }
            )
        return build_output(df.index, action, dist, reasons, evidence, self.warmup())
