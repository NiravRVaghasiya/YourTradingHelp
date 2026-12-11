"""Pack N, indices, ETFs and breadth (spec 6.2.7), market pack `breadth`.

Breadth is computed from the symbols YourTradingHelp holds (the profile watchlist, the configured
`context.universe` and the frame itself), so it needs a broad universe to mean anything: with fewer
than `min_symbols` symbols on a bar the value is NaN instead of a misleading figure. Built: McClellan
oscillator and summation index, Arms index (TRIN), new highs minus new lows, percent above the 20-,
50- and 200-bar SMA, sector rotation (relative strength of the sector ETFs in the universe against
the benchmark), VIX term structure (VIX9D, VIX, VIX3M, VIX6M from the stored context) and the
optional put/call ratio (only when a series `PUTCALL` was imported; no free source is wired).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.core.enums import AssetClass
from yourtradinghelp.features import _math
from yourtradinghelp.features._ctx import asof_frame, asof_value, get_series, universe_close
from yourtradinghelp.features.base import Category, Indicator, IndicatorContext, register_indicator

PACK = "breadth"
SECTOR_ETFS = (
    "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC", "SMH", "XBI",
)  # fmt: skip
INDEX_CLASSES: set[AssetClass] = {"equity", "etf_index"}


def _frame(df: pd.DataFrame, cols: Mapping[str, object]) -> pd.DataFrame:
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()}, index=df.index)


class MinParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_symbols: int = Field(5, ge=2)


class _Mixin:
    category: ClassVar[Category] = "context"
    pack: ClassVar[str] = PACK
    asset_classes: ClassVar[set[AssetClass]] = INDEX_CLASSES
    params_model: ClassVar[type[BaseModel]] = MinParams


def _ffill_tail(x: np.ndarray) -> np.ndarray:
    """Forward-fill NaNs after the first valid value (an EMA chain must not break on a gap)."""
    return pd.Series(x).ffill().to_numpy()


@register_indicator
class McClellan(_Mixin, Indicator):
    id = "mcclellan"
    outputs: ClassVar[list[str]] = ["oscillator", "summation"]
    reference = (
        "McClellan oscillator and summation index: EMA19 minus EMA39 of the ratio-adjusted net "
        "advances 1000 x (A - D) / (A + D) over the universe, summation = running sum of the "
        "oscillator (Sherman and Marian McClellan)"
    )

    def warmup(self) -> int:
        return 40

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        c = universe_close(ctx, df, include_self=True)
        d = c.diff()
        adv, dec, n = (d > 0).sum(axis=1), (d < 0).sum(axis=1), d.notna().sum(axis=1)
        ratio = 1000.0 * (adv - dec) / (adv + dec).where(adv + dec > 0)
        rana = _ffill_tail(ratio.where(n >= int(self.p.min_symbols)).to_numpy(float))
        osc = _math.ema(rana, 19) - _math.ema(rana, 39)
        summ = np.nancumsum(np.where(np.isnan(osc), 0.0, osc))
        return _frame(df, {"oscillator": osc, "summation": np.where(np.isnan(osc), np.nan, summ)})


@register_indicator
class Trin(_Mixin, Indicator):
    id = "trin"
    outputs: ClassVar[list[str]] = ["trin"]
    reference = (
        "Arms index (Richard Arms): (advancing / declining issues) over (advancing / declining "
        "volume) across the universe. Below 1 is strength, above 1 is weakness"
    )

    def warmup(self) -> int:
        return 2

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        c = universe_close(ctx, df, include_self=True)
        v = universe_close(ctx, df, field="volume", include_self=True)
        d = c.diff()
        adv, dec = (d > 0).sum(axis=1), (d < 0).sum(axis=1)
        av = v.where(d > 0).sum(axis=1)
        dv = v.where(d < 0).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (adv / dec.where(dec > 0)) / (av / dv.where(dv > 0))
        return _frame(df, {"trin": t.where(d.notna().sum(axis=1) >= int(self.p.min_symbols))})


class HlParams(MinParams):
    n: int = Field(252, ge=5)


@register_indicator
class NewHighsLows(_Mixin, Indicator):
    id = "new_highs_lows"
    params_model = HlParams
    outputs: ClassVar[list[str]] = ["net", "net_pct"]
    reference = (
        "New highs minus new lows: universe symbols closing at their n-bar high minus those at "
        "their n-bar low (default 252 bars, a 52-week high), as a count and as a percent of symbols"
    )

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        c = universe_close(ctx, df, include_self=True)
        n = int(self.p.n)
        hi = (c >= c.rolling(n).max()) & c.rolling(n).max().notna()
        lo = (c <= c.rolling(n).min()) & c.rolling(n).min().notna()
        cnt = c.rolling(n).max().notna().sum(axis=1)
        net = hi.sum(axis=1) - lo.sum(axis=1)
        ok = cnt >= int(self.p.min_symbols)
        return _frame(
            df, {"net": net.where(ok), "net_pct": (100.0 * net / cnt.where(cnt > 0)).where(ok)}
        )


@register_indicator
class PctAboveSma(_Mixin, Indicator):
    id = "pct_above_sma"
    outputs: ClassVar[list[str]] = ["above20", "above50", "above200"]
    reference = "Percent of the universe closing above its 20-, 50- and 200-bar SMA (participation)"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        c = universe_close(ctx, df, include_self=True)
        cols: dict[str, object] = {}
        for n in (20, 50, 200):
            sma = c.rolling(n).mean()
            ok = sma.notna().sum(axis=1)
            share = 100.0 * ((c > sma) & sma.notna()).sum(axis=1) / ok.where(ok > 0)
            cols[f"above{n}"] = share.where(ok >= int(self.p.min_symbols))
        return _frame(df, cols)


class RotationParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(60, ge=2)


@register_indicator
class SectorRotation(Indicator):
    id = "sector_rotation"
    category = "context"
    pack = PACK
    inputs: ClassVar[set] = {"ohlcv", "benchmark"}  # type: ignore[type-arg]
    params_model = RotationParams
    outputs: ClassVar[list[str]] = ["rs_top", "rs_bottom", "dispersion", "n_sectors"]
    reference = (
        "Sector rotation: n-bar return of each sector ETF in the universe minus the benchmark's "
        "(SPY); the best and worst excess return, their standard deviation and the number of sectors"
    )
    asset_classes: ClassVar[set[AssetClass]] = INDEX_CLASSES

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        nan = np.full(len(df), np.nan)
        b = ctx.benchmark
        sec = universe_close(ctx, df, [s for s in SECTOR_ETFS if s in ctx.universe])
        if b is None or b.empty or sec.shape[1] == 0:
            return _frame(
                df, {"rs_top": nan, "rs_bottom": nan, "dispersion": nan, "n_sectors": nan}
            )
        n = int(self.p.n)
        bc = b["close"].astype(float)
        bc = bc[~bc.index.duplicated(keep="last")].reindex(df.index).ffill(limit=3)
        ex = sec.pct_change(n).sub(bc.pct_change(n), axis=0)
        k = ex.notna().sum(axis=1)
        return _frame(
            df,
            {
                "rs_top": ex.max(axis=1), "rs_bottom": ex.min(axis=1),
                "dispersion": ex.std(axis=1, ddof=0), "n_sectors": k.astype(float),
            },
        )  # fmt: skip


@register_indicator
class VixTerm(Indicator):
    id = "vix_term"
    category = "context"
    pack = PACK
    inputs: ClassVar[set] = {"ohlcv", "context"}  # type: ignore[type-arg]
    outputs: ClassVar[list[str]] = ["vix9d_vix", "vix_vix3m", "vix3m_vix6m", "backwardation"]
    reference = (
        "Shape of the fear curve from the stored CBOE series VIX9D, VIX, VIX3M and VIX6M as of each "
        "bar's close: the three ratios and backwardation = 1 when VIX is above VIX3M (stress)"
    )
    asset_classes: ClassVar[set[AssetClass]] = {"equity", "etf_index", "commodity", "fx", "crypto"}

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        v9, v, v3, v6 = (asof_value(df, ctx, k) for k in ("VIX9D", "VIX", "VIX3M", "VIX6M"))
        with np.errstate(divide="ignore", invalid="ignore"):
            return _frame(
                df,
                {
                    "vix9d_vix": v9 / v, "vix_vix3m": v / v3, "vix3m_vix6m": v3 / v6,
                    "backwardation": np.where(np.isnan(v / v3), np.nan, (v > v3).astype(float)),
                },
            )  # fmt: skip


@register_indicator
class PutCall(Indicator):
    id = "put_call"
    category = "context"
    pack = PACK
    inputs: ClassVar[set] = {"ohlcv", "context"}  # type: ignore[type-arg]
    outputs: ClassVar[list[str]] = ["pcr", "pcr_sma10"]
    reference = (
        "Put/call ratio (optional, needs an imported `PUTCALL` series) and its 10-observation mean, "
        "as of each bar's close"
    )

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        s = get_series(ctx, "PUTCALL")
        if s is None:
            nan = np.full(len(df), np.nan)
            return _frame(df, {"pcr": nan, "pcr_sma10": nan})
        s = s.assign(sma=s["value"].rolling(10, min_periods=5).mean())
        a = asof_frame(df, s, ["value", "sma"])
        return _frame(df, {"pcr": a["value"], "pcr_sma10": a["sma"]})
