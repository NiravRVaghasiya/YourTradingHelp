"""Pack M, commodities and futures (spec 6.2.7), market pack `commodity`.

Built: term structure and roll yield from a stored second-contract price (`FRONT2`, "ML when the
data exists"), EIA weekly crude inventories against the same week's average of the previous five
years, and the gold/silver and copper/gold ratios from the universe. CFTC positioning is the `cot`
indicator (pack K) and month seasonality is `seasonality` (pack I); both serve commodities.
Not built: back-adjusted continuous contracts and roll dates, because the spec itself says the
futures adapter is not part of v2.1 (decided, default accepted). Never verified against live data.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.core.enums import AssetClass
from yourtradinghelp.features._ctx import asof_frame, asof_value, get_series, universe_close
from yourtradinghelp.features.base import Category, Indicator, IndicatorContext, register_indicator

PACK = "commodity"


def _frame(df: pd.DataFrame, cols: Mapping[str, object]) -> pd.DataFrame:
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()}, index=df.index)


class _Mixin:
    category: ClassVar[Category] = "context"
    pack: ClassVar[str] = PACK
    asset_classes: ClassVar[set[AssetClass]] = {"commodity"}


@register_indicator
class TermStructure(_Mixin, Indicator):
    id = "term_structure"
    inputs: ClassVar[set] = {"ohlcv", "context"}  # type: ignore[type-arg]
    outputs: ClassVar[list[str]] = ["roll_yield", "contango"]
    reference = (
        "Term structure from the front close and the stored second-month price (series FRONT2): "
        "roll yield = (front / second - 1) x 12 (annualised, one month apart; positive is "
        "backwardation, the long holder earns it) and contango = 1 when the second month is higher"
    )

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        f2 = asof_value(df, ctx, "FRONT2")
        f1 = df["close"].to_numpy(float)
        return _frame(
            df,
            {
                "roll_yield": (f1 / f2 - 1.0) * 12.0,
                "contango": np.where(np.isnan(f2), np.nan, (f2 > f1)),
            },
        )


@register_indicator
class EiaInventory(_Mixin, Indicator):
    id = "eia_inventory"
    category = "fundamental"
    inputs: ClassVar[set] = {"ohlcv", "context"}  # type: ignore[type-arg]
    outputs: ClassVar[list[str]] = ["inventory", "vs_5y", "z"]
    reference = (
        "EIA weekly crude stocks (series EIA_CRUDE, available 5 days after the week ends): the "
        "level, its gap to the mean of the same week (within 3 days of the calendar date) in the "
        "five previous years and that gap in standard deviations of those years. Oil only"
    )

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        s = get_series(ctx, "EIA_CRUDE")
        if s is None:
            nan = np.full(len(df), np.nan)
            return _frame(df, {"inventory": nan, "vs_5y": nan, "z": nan})
        ts = pd.to_datetime(s["ts"], utc=True).dt.tz_localize(None)
        val = s["value"].to_numpy(float)
        gap = np.full(len(s), np.nan)
        z = np.full(len(s), np.nan)
        for i, t in enumerate(ts):
            ref = []
            for y in range(1, 6):
                t0 = t - pd.DateOffset(years=y)
                m = (ts >= t0 - pd.Timedelta(days=3)) & (ts <= t0 + pd.Timedelta(days=3))
                if m.any():
                    ref.append(float(val[np.flatnonzero(m)[0]]))
            if len(ref) >= 3:
                gap[i] = val[i] - np.mean(ref)
                sd = np.std(ref, ddof=1)
                z[i] = gap[i] / sd if sd > 0 else np.nan
        a = asof_frame(df, s.assign(gap=gap, z=z), ["value", "gap", "z"])
        return _frame(df, {"inventory": a["value"], "vs_5y": a["gap"], "z": a["z"]})


class RatioParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(252, ge=10)


@register_indicator
class MetalRatios(_Mixin, Indicator):
    id = "metal_ratios"
    params_model = RatioParams
    outputs: ClassVar[list[str]] = ["gold_silver", "copper_gold", "gs_z", "cg_z"]
    reference = (
        "Gold/silver and copper/gold price ratios from the symbols GOLD, SILVER and COPPER held "
        "(the frame counts as its own symbol) and their z-scores over n bars; a rising copper/gold "
        "ratio reads as growth, a rising gold/silver ratio as fear"
    )

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        nan = pd.Series(np.nan, index=df.index)
        u = universe_close(ctx, df, ["GOLD", "SILVER", "COPPER"], include_self=True)
        g, s, c = (u[k] if k in u else nan for k in ("GOLD", "SILVER", "COPPER"))
        gs, cg = g / s, c / g
        n = int(self.p.n)

        def z(x: pd.Series) -> pd.Series:
            return (x - x.rolling(n).mean()) / x.rolling(n).std(ddof=0).where(lambda v: v > 0)

        return _frame(df, {"gold_silver": gs, "copper_gold": cg, "gs_z": z(gs), "cg_z": z(cg)})
