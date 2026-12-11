"""Pack K, forex (spec 6.2.7), market pack `fx`.

Built here: currency strength meter (8 majors from the crosses held), interest-rate differential and
carry with its 3-year percentile, dollar index proxy and correlation with it, CFTC Commitments of
Traders positioning (also used by commodities, strategy 33) and round-number levels.
Already built in Week 6 and not duplicated: average daily range and its share used today (`adr`),
the Asian range (pack G `session_ranges`), the swap / rollover rate (instruments.yaml, cost models).

Rates and COT are stored by `data/market_context.py` and read through the stored series, so a value
is never used before its `available_from`. Never verified against live data.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.core.enums import AssetClass
from yourtradinghelp.features import _math
from yourtradinghelp.features._ctx import asof_frame, asof_with_pct, get_series, universe_close
from yourtradinghelp.features.base import Category, Indicator, IndicatorContext, register_indicator

PACK = "fx"
MAJORS = ("USD", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD")
# ICE US Dollar Index weights (the six currencies of the basket)
DXY_W = {"EUR": 0.576, "JPY": 0.136, "GBP": 0.119, "CAD": 0.091, "SEK": 0.042, "CHF": 0.036}
FX_CLASSES: set[AssetClass] = {"fx"}


def _frame(df: pd.DataFrame, cols: Mapping[str, object]) -> pd.DataFrame:
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()}, index=df.index)


def _ccy(sym: str | None) -> tuple[str, str] | None:
    s = (sym or "").replace("/", "").upper()
    return (s[:3], s[3:6]) if len(s) == 6 and s.isalpha() else None


def _pairs(ctx: IndicatorContext, df: pd.DataFrame) -> pd.DataFrame:
    c = universe_close(ctx, df, include_self=True)
    keep = [s for s in c.columns if _ccy(s) is not None]
    return c[keep]


class _Mixin:
    category: ClassVar[Category] = "context"
    pack: ClassVar[str] = PACK
    asset_classes: ClassVar[set[AssetClass]] = FX_CLASSES


class StrengthParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(20, ge=1)


@register_indicator
class CurrencyStrength(_Mixin, Indicator):
    id = "currency_strength"
    category = "momentum"
    params_model = StrengthParams
    outputs: ClassVar[list[str]] = ["base", "quote", "diff", "n_pairs"]
    reference = (
        "Currency strength meter: each major currency's mean n-bar log return against the others "
        "over the crosses held (up to 28), signed by its side of the pair; base and quote of the "
        "frame's own pair, their difference and how many pairs were used"
    )

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        nan = np.full(len(df), np.nan)
        me = _ccy(ctx.symbol)
        px = _pairs(ctx, df)
        if me is None or px.shape[1] == 0:
            return _frame(df, {"base": nan, "quote": nan, "diff": nan, "n_pairs": nan})
        lr = px.apply(np.log).diff(int(self.p.n))
        parts: dict[str, list[pd.Series]] = {m: [] for m in MAJORS}
        for sym in px.columns:
            b, q = _ccy(sym)  # type: ignore[misc]
            if b in parts:
                parts[b].append(lr[sym])
            if q in parts:
                parts[q].append(-lr[sym])
        strength = {m: pd.concat(v, axis=1).mean(axis=1) for m, v in parts.items() if v}
        s_b = strength.get(me[0], pd.Series(np.nan, index=df.index))
        s_q = strength.get(me[1], pd.Series(np.nan, index=df.index))
        return _frame(
            df, {"base": s_b, "quote": s_q, "diff": s_b - s_q, "n_pairs": lr.notna().sum(axis=1)}
        )


class CarryParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(36, ge=4)  # observations in the percentile window (36 months = 3 years)


@register_indicator
class Carry(_Mixin, Indicator):
    id = "carry"
    category = "fundamental"
    inputs: ClassVar[set] = {"ohlcv", "context"}  # type: ignore[type-arg]
    params_model = CarryParams
    outputs: ClassVar[list[str]] = ["diff", "pct"]
    reference = (
        "Interest-rate differential (base minus quote, percentage points, FRED short-term rates "
        "stored as RATE:<CCY>, monthly) and its percentile over the last n observations; the "
        "direction of the swap and the carry return of holding the pair"
    )

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        nan = np.full(len(df), np.nan)
        me = _ccy(ctx.symbol)
        sb = get_series(ctx, f"RATE:{me[0]}") if me else None
        sq = get_series(ctx, f"RATE:{me[1]}") if me else None
        if sb is None or sq is None:
            return _frame(df, {"diff": nan, "pct": nan})
        # the differential changes whenever either rate is published
        ev = pd.concat(
            [
                sb[["available_from", "value"]].rename(columns={"value": "b"}),
                sq[["available_from", "value"]].rename(columns={"value": "q"}),
            ]
        ).sort_values("available_from", kind="stable")
        ev[["b", "q"]] = ev[["b", "q"]].ffill()
        ev = ev.dropna()
        ev["diff"] = ev["b"] - ev["q"]
        n = int(self.p.n)
        ev["pct"] = ev["diff"].rolling(n, min_periods=max(2, n // 4)).apply(
            lambda w: float((w <= w[-1]).mean()), raw=True
        )  # fmt: skip
        a = asof_frame(df, ev, ["diff", "pct"])
        return _frame(df, {"diff": a["diff"], "pct": a["pct"]})


class UsdParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(60, ge=5)


@register_indicator
class DollarIndex(_Mixin, Indicator):
    id = "dollar_index"
    category = "context"
    params_model = UsdParams
    outputs: ClassVar[list[str]] = ["usd_index", "corr"]
    reference = (
        "Dollar index proxy from the majors held, with the ICE DXY weights renormalised over the "
        "pairs present, and the n-bar correlation of the frame's returns with the proxy's"
    )

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        nan = np.full(len(df), np.nan)
        px = _pairs(ctx, df)
        num = pd.Series(0.0, index=df.index)
        den = pd.Series(0.0, index=df.index)
        for sym in px.columns:
            b, q = _ccy(sym)  # type: ignore[misc]
            if b == "USD" and q in DXY_W:
                w, sign = DXY_W[q], 1.0
            elif q == "USD" and b in DXY_W:
                w, sign = DXY_W[b], -1.0
            else:
                continue
            ok = px[sym].notna()
            num = num + (w * sign * np.log(px[sym])).where(ok, 0.0)
            den = den + w * ok
        usd = (num / den.where(den > 0)).rename("u")
        r_u = usd.diff()
        r_s = df["close"].astype(float).apply(np.log).diff()
        corr = r_s.rolling(int(self.p.n)).corr(r_u)
        return _frame(
            df, {"usd_index": 50.14348112 * np.exp(usd) if usd.notna().any() else nan, "corr": corr}
        )


class CotParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(156, ge=8)  # 3 years of weekly reports


@register_indicator
class Cot(Indicator):
    id = "cot"
    category = "positioning"
    pack = PACK
    inputs: ClassVar[set] = {"ohlcv", "context"}  # type: ignore[type-arg]
    params_model = CotParams
    outputs: ClassVar[list[str]] = ["comm_net", "comm_pct", "noncomm_net", "noncomm_pct"]
    reference = (
        "CFTC Commitments of Traders: net commercial and non-commercial positions and their "
        "percentile over the last n weekly reports (default 3 years), used from the trading day "
        "after the Friday release; for FX and commodities"
    )
    asset_classes: ClassVar[set[AssetClass]] = {"fx", "commodity"}

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        c = asof_with_pct(df, ctx, "COT_COMM", n)
        nc = asof_with_pct(df, ctx, "COT_NONCOMM", n)
        return _frame(
            df,
            {
                "comm_net": c["value"], "comm_pct": c["pct"],
                "noncomm_net": nc["value"], "noncomm_pct": nc["pct"],
            },
        )  # fmt: skip


class RoundParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step_pips: int = Field(50, ge=1)
    tol_pips: float = Field(5.0, gt=0)


@register_indicator
class RoundLevels(_Mixin, Indicator):
    id = "round_levels"
    category = "pattern"
    params_model = RoundParams
    outputs: ClassVar[list[str]] = ["dist_pips", "dist_atr", "at_level"]
    reference = (
        "Distance of the close to the nearest round-number level (every 50 pips: the 00 and 50 "
        "levels), in pips and in ATR14, and a flag when within `tol_pips`. Pip size from "
        "instruments.yaml, else 0.01 for JPY pairs and 0.0001"
    )

    def warmup(self) -> int:
        return 15

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        me = _ccy(ctx.symbol)
        pip = ctx.pip_size or (0.01 if me and "JPY" in me else 0.0001)
        step = pip * int(self.p.step_pips)
        c = df["close"].to_numpy(float)
        dist = c - np.round(c / step) * step
        atr = _math.atr_wilder(df, 14)
        with np.errstate(divide="ignore", invalid="ignore"):
            d_atr = np.where(atr > 0, np.abs(dist) / atr, np.nan)
        d_pips = dist / pip
        return _frame(
            df,
            {
                "dist_pips": d_pips, "dist_atr": d_atr,
                "at_level": (np.abs(d_pips) <= float(self.p.tol_pips)).astype(float),
            },
        )  # fmt: skip
