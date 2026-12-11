"""Pack I, long-term and position (spec 6.2.7), style pack `position`.

Built: n-period SMA on weekly or monthly bars (10-month, 40-week, 200-week) with an "above" flag,
Weinstein stage from the 30-week SMA, Coppock curve, weekly and monthly MACD histogram and RSI,
drawdown from the all-time high and time since it, seasonality (turn of the month, month-of-year
average), volatility-targeting weight, Mayer Multiple and Shiller CAPE (from the context series).
Deferred: dual momentum (needs the watchlist universe, Week 7).

Higher-timeframe values come from `data.resample` (completed bars only) and `features.htf`
(visible from the higher bar's `close_ts`), so a daily bar never sees the unfinished week or month.
The bars frame must carry `close_ts`; its timeframe is `base` (default `1d`).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.core import clock
from yourtradinghelp.core.enums import Style
from yourtradinghelp.data.resample import resample_bars
from yourtradinghelp.features import _math
from yourtradinghelp.features.base import (
    Category,
    Indicator,
    IndicatorContext,
    IndicatorError,
    register_indicator,
)
from yourtradinghelp.features.htf import htf_feature

PACK = "position"


def _frame(df: pd.DataFrame, cols: Mapping[str, Any]) -> pd.DataFrame:
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()}, index=df.index)


def _htf(df: pd.DataFrame, ctx: IndicatorContext, tf: str, fn, prefix: str = "") -> pd.DataFrame:  # type: ignore[no-untyped-def]
    if "close_ts" not in df.columns:
        raise IndicatorError("position indicators need the close_ts column")
    hb = resample_bars(df, ctx.calendar or "xnys", tf, base_tf="1d")
    if hb.empty:
        return pd.DataFrame(index=df.index)
    return htf_feature(df, hb, fn, prefix=prefix)


class _Mixin:
    category: ClassVar[Category] = "trend"
    pack: ClassVar[str] = PACK
    styles: ClassVar[set[Style]] = {"position", "swing"}


class HtfSmaParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tf: str = Field("1M", pattern="^(1w|1M)$")
    n: int = Field(10, ge=2)


@register_indicator
class HtfSma(_Mixin, Indicator):
    id = "htf_sma"
    params_model = HtfSmaParams
    outputs: ClassVar[list[str]] = ["sma", "above"]
    reference = "SMA of completed weekly or monthly closes (Faber 10-month, 40-week, 200-week); above = daily close over it"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        al = _htf(df, ctx, self.p.tf, lambda h: h["close"].rolling(n).mean().rename("sma"))
        sma = al["sma"] if "sma" in al else pd.Series(np.nan, index=df.index)
        return _frame(
            df, {"sma": sma, "above": (df["close"] > sma).astype(float).where(sma.notna())}
        )


@register_indicator
class WeinsteinStage(_Mixin, Indicator):
    id = "weinstein_stage"
    outputs: ClassVar[list[str]] = ["stage"]
    reference = "Weinstein stage 1-4 from the slope of the 30-week SMA (over 4 weeks, flat within 0.5%) and price against it: 1 base, 2 advance, 3 top, 4 decline"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        def slope(h: pd.DataFrame) -> pd.DataFrame:
            sma = h["close"].rolling(30).mean()
            return pd.DataFrame({"sma": sma, "slope": sma / sma.shift(4) - 1.0})

        al = _htf(df, ctx, "1w", slope)
        if al.empty:
            return _frame(df, {"stage": np.full(len(df), np.nan)})
        above = df["close"] > al["sma"]
        rising, falling = al["slope"] > 0.005, al["slope"] < -0.005
        stage = np.where(
            above & rising, 2.0, np.where(~above & falling, 4.0, np.where(above, 3.0, 1.0))
        )
        return _frame(df, {"stage": pd.Series(stage, index=df.index).where(al["slope"].notna())})


@register_indicator
class Coppock(_Mixin, Indicator):
    id = "coppock"
    outputs: ClassVar[list[str]] = ["coppock"]
    reference = "Coppock curve (Coppock): 10-month weighted average of the 14- and 11-month rate of change of completed monthly closes"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        def fn(h: pd.DataFrame) -> pd.Series:
            roc = h["close"].pct_change(14) + h["close"].pct_change(11)
            w = np.arange(1, 11, dtype=float)
            return (
                roc.rolling(10)
                .apply(lambda x: float(np.dot(x, w) / w.sum()), raw=True)
                .rename("coppock")
            )

        al = _htf(df, ctx, "1M", fn)
        return _frame(
            df, {"coppock": al["coppock"] if "coppock" in al else np.full(len(df), np.nan)}
        )


def _macd_hist(c: pd.Series) -> pd.Series:
    a = c.to_numpy(float)
    macd = _math.ema(a, 12) - _math.ema(a, 26)
    return pd.Series(macd - _math.ema(macd, 9), index=c.index)


def _rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff().to_numpy(float)
    up, dn = _math.wilder(np.where(d > 0, d, 0.0), n), _math.wilder(np.where(d < 0, -d, 0.0), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.Series(100 - 100 / (1 + up / dn), index=c.index)


@register_indicator
class HtfMomentum(_Mixin, Indicator):
    id = "htf_momentum"
    category = "momentum"
    outputs: ClassVar[list[str]] = ["w_macd_hist", "w_rsi", "m_macd_hist", "m_rsi"]
    reference = "Weekly and monthly MACD(12,26,9) histogram and RSI(14) on completed higher bars"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        cols: dict[str, pd.Series | np.ndarray] = {}
        for tf, p in (("1w", "w"), ("1M", "m")):
            al = _htf(
                df, ctx, tf,
                lambda h: pd.DataFrame({"macd_hist": _macd_hist(h["close"]), "rsi": _rsi(h["close"])}),
            )  # fmt: skip
            for k in ("macd_hist", "rsi"):
                cols[f"{p}_{k}"] = al[k] if k in al else np.full(len(df), np.nan)
        return _frame(df, cols)


@register_indicator
class DrawdownAth(_Mixin, Indicator):
    id = "drawdown_ath"
    category = "volatility"
    outputs: ClassVar[list[str]] = ["drawdown", "bars_since_ath"]
    reference = "Drawdown of the close from its running all-time high (from the start of the data) and the number of bars since that high"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        c = df["close"]
        peak = c.cummax()
        pos = pd.Series(np.where(c >= peak, np.arange(len(c)), np.nan), index=df.index).ffill()
        return _frame(df, {"drawdown": c / peak - 1.0, "bars_since_ath": np.arange(len(c)) - pos})


@register_indicator
class Seasonality(_Mixin, Indicator):
    id = "seasonality"
    category = "statistical"
    outputs: ClassVar[list[str]] = ["turn_of_month", "moy_avg"]
    reference = "Calendar effects: turn_of_month = last trading day of the month and the first three of the next (from the exchange calendar); moy_avg = mean return of earlier years' same calendar month (completed months only, NaN in the first year)"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        cal = ctx.calendar or "xnys"
        keys = clock.session_keys(cal, pd.DatetimeIndex(df.index))
        ym = pd.Series(keys.to_period("M"), index=df.index)
        tom = np.zeros(len(df))
        cache: dict[pd.Period, tuple[date, list[date]]] = {}
        for i, (k, p) in enumerate(zip(keys, ym, strict=True)):
            if p not in cache:
                days = clock.session_dates(cal, p.start_time.date(), p.end_time.date())
                cache[p] = (days[-1], days[:3]) if days else (k.date(), [])
            last, first3 = cache[p]
            tom[i] = 1.0 if k.date() == last or k.date() in first3 else 0.0
        c = df["close"].groupby(ym).last()
        mret = c / c.shift(1) - 1.0
        moy = pd.Series(pd.PeriodIndex(mret.index).month, index=mret.index)
        # a month's return is known only once the month has closed: use earlier years' months
        avg = mret.groupby(moy).transform(lambda x: x.shift(1).expanding().mean())
        # same month-of-year, previous years only; the current month's own return never enters
        cur = pd.Series(ym.map(avg).to_numpy(), index=df.index)
        return _frame(df, {"turn_of_month": tom, "moy_avg": cur})


class VolTargetParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: float = Field(0.12, gt=0)
    n: int = Field(60, ge=5)
    periods: int = Field(252, ge=1)


@register_indicator
class VolTargetWeight(_Mixin, Indicator):
    id = "vol_target_weight"
    category = "volatility"
    params_model = VolTargetParams
    outputs: ClassVar[list[str]] = ["weight"]
    reference = "Volatility-targeting weight: target annual volatility over realised annual volatility of the last n bars, capped at 1 (no leverage)"

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        r = df["close"].pct_change()
        vol = r.rolling(int(self.p.n)).std() * np.sqrt(self.p.periods)
        w = (self.p.target / vol.where(vol > 0)).clip(upper=1.0)
        out = _frame(df, {"weight": w})
        out.iloc[: self.warmup() - 1] = np.nan
        return out


@register_indicator
class MayerMultiple(_Mixin, Indicator):
    id = "mayer_multiple"
    outputs: ClassVar[list[str]] = ["mayer"]
    reference = "Mayer Multiple (Trace Mayer): close over its 200-day SMA, for bitcoin's long-term over- or undervaluation"
    asset_classes: ClassVar[set] = {"crypto"}  # type: ignore[type-arg]

    def warmup(self) -> int:
        return 200

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        return _frame(df, {"mayer": df["close"] / df["close"].rolling(200).mean()})


@register_indicator
class ShillerCape(_Mixin, Indicator):
    id = "shiller_cape"
    category = "fundamental"
    inputs: ClassVar[set] = {"ohlcv", "context"}  # type: ignore[type-arg]
    outputs: ClassVar[list[str]] = ["cape"]
    reference = "Shiller CAPE (monthly) read from the stored context series 'CAPE' as of each bar's close, never before its available_from"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        s = ctx.context.get("CAPE")
        if s is None or s.empty or "close_ts" not in df.columns:
            return _frame(df, {"cape": np.full(len(df), np.nan)})
        right = s.sort_values("available_from")[["available_from", "value"]].copy()
        right["available_from"] = pd.to_datetime(right["available_from"], utc=True).astype(
            "datetime64[ns, UTC]"
        )
        left = pd.DataFrame(
            {
                "close_ts": pd.to_datetime(df["close_ts"], utc=True).astype("datetime64[ns, UTC]"),
                "_p": np.arange(len(df)),
            }
        ).sort_values("close_ts")
        m = pd.merge_asof(
            left, right, left_on="close_ts", right_on="available_from", direction="backward"
        ).sort_values("_p")
        return _frame(df, {"cape": m["value"].to_numpy()})


class DualMomParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    months: int = Field(12, ge=1)


@register_indicator
class DualMomentum(_Mixin, Indicator):
    id = "dual_momentum"
    category = "momentum"
    inputs: ClassVar[set] = {"ohlcv", "context"}  # type: ignore[type-arg]
    params_model = DualMomParams
    outputs: ClassVar[list[str]] = ["ret", "rf", "rank", "peers"]
    reference = (
        "Dual momentum (Antonacci): ret = return over `months` x 21 bars; rf = the 3-month T-bill "
        "rate (FRED DTB3, as published by the bar) scaled to the same span; rank = share of the "
        "other watchlist symbols this one out-returned (1 is best, NaN without peers); peers = "
        "their number. Absolute leg: ret > rf. Relative leg: rank in the top 20%"
    )
    asset_classes: ClassVar[set] = {"equity", "etf_index"}  # type: ignore[type-arg]

    def warmup(self) -> int:
        return int(self.p.months) * 21 + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        from yourtradinghelp.features._ctx import asof_value, universe_close

        n = int(self.p.months) * 21
        own = df["close"].astype(float)
        ret = own / own.shift(n) - 1.0
        rf = pd.Series(asof_value(df, ctx, "DTB3") / 100.0 * self.p.months / 12.0, index=df.index)
        peers_c = universe_close(ctx, df)
        peers = peers_c.shape[1]
        if peers:
            pr = peers_c / peers_c.shift(n) - 1.0
            beaten = pr.lt(ret, axis=0).sum(axis=1)
            valid = pr.notna().sum(axis=1)
            rank = (beaten / valid.where(valid > 0)).where(ret.notna())
            cnt = valid.astype(float)
        else:
            rank = pd.Series(np.nan, index=df.index)
            cnt = pd.Series(0.0, index=df.index)
        return _frame(df, {"ret": ret, "rf": rf.fillna(0.0), "rank": rank, "peers": cnt})


@register_indicator
class WeinsteinEntry(_Mixin, Indicator):
    id = "weinstein_entry"
    outputs: ClassVar[list[str]] = ["breakout", "stage4", "week"]
    reference = (
        "Weinstein stage-2 entry from completed weekly bars: the weekly close crosses above a "
        "rising 30-week SMA (its 4-week slope above zero) on volume at least 2x the previous "
        "10-week average = breakout; stage4 = weekly close below a falling 30-week SMA; week = the "
        "weekly bar's close time, so a consumer can act once per week"
    )
    styles: ClassVar[set[Style]] = {"position", "swing"}

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        def fn(h: pd.DataFrame) -> pd.DataFrame:
            c, v = h["close"], h["volume"]
            sma = c.rolling(30).mean()
            rising = sma > sma.shift(4)
            cross = (c > sma) & (c.shift(1) <= sma.shift(1))
            vol_ok = v >= 2.0 * v.shift(1).rolling(10).mean()
            falling = sma < sma.shift(4)
            ok = sma.notna() & sma.shift(4).notna()
            return pd.DataFrame(
                {
                    "breakout": (cross & rising & vol_ok).astype(float).where(ok),
                    "stage4": ((c < sma) & falling).astype(float).where(ok),
                    "week": pd.to_datetime(h["close_ts"], utc=True).astype("int64") / 1e9,
                }
            )

        al = _htf(df, ctx, "1w", fn)
        if al.empty:
            nan = np.full(len(df), np.nan)
            return _frame(df, {"breakout": nan, "stage4": nan, "week": nan})
        return _frame(df, {k: al[k] for k in ("breakout", "stage4", "week")})
