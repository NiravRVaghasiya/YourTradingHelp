"""Pack H, swing and patterns (spec 6.2.7), style pack `swing`.

Built: NR4/NR7 and inside bars, Heikin-Ashi trend and streak, swing structure (pivots confirmed
after n bars, higher highs and lows, break of structure), Fibonacci retracement of the last
confirmed swing, Elder Impulse, TD Sequential setup (the 9-count), multi-timeframe agreement score
and pocket pivot. Deferred: TD countdown (13), Darvas box and the volatility contraction
pattern (they feed strategy 29, Week 7).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.core.enums import Style
from yourtradinghelp.data.resample import resample_bars
from yourtradinghelp.features import _math
from yourtradinghelp.features.base import (
    Category,
    Indicator,
    IndicatorContext,
    n_params,
    register_indicator,
)
from yourtradinghelp.features.htf import htf_feature

PACK = "swing"


def _frame(df: pd.DataFrame, cols: Mapping[str, Any]) -> pd.DataFrame:
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()}, index=df.index)


class _Mixin:
    category: ClassVar[Category] = "pattern"
    pack: ClassVar[str] = PACK
    styles: ClassVar[set[Style]] = {"swing", "position", "day"}


@register_indicator
class NrInside(_Mixin, Indicator):
    id = "nr_inside"
    outputs: ClassVar[list[str]] = ["nr4", "nr7", "inside"]
    reference = "NR4 and NR7 (Crabel): the narrowest range of the last 4 / 7 bars; inside bar: high below and low above the previous bar's"

    def warmup(self) -> int:
        return 7

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        r = df["high"] - df["low"]
        nr4 = (r <= r.rolling(4).min()).astype(float)
        nr7 = (r <= r.rolling(7).min()).astype(float)
        inside = ((df["high"] < df["high"].shift(1)) & (df["low"] > df["low"].shift(1))).astype(
            float
        )
        return _frame(df, {"nr4": nr4, "nr7": nr7, "inside": inside})


@register_indicator
class HeikinAshi(_Mixin, Indicator):
    id = "heikin_ashi"
    outputs: ClassVar[list[str]] = ["ha_open", "ha_close", "trend", "streak"]
    reference = "Heikin-Ashi candles (the open is seeded from the first bar and forgets it geometrically); trend +1/-1 from the candle colour, streak = signed run length"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        o, h, lo, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        hac = (o + h + lo + c) / 4.0
        hao = np.empty(len(c))
        for i in range(len(c)):
            hao[i] = (o[0] + c[0]) / 2.0 if i == 0 else (hao[i - 1] + hac[i - 1]) / 2.0
        trend = np.where(hac >= hao, 1.0, -1.0)
        streak = np.zeros(len(c))
        for i in range(len(c)):
            streak[i] = trend[i] if i == 0 or trend[i] != trend[i - 1] else streak[i - 1] + trend[i]
        return _frame(df, {"ha_open": hao, "ha_close": hac, "trend": trend, "streak": streak})


@register_indicator
class SwingStructure(_Mixin, Indicator):
    id = "swing_structure"
    params_model = n_params(3)
    outputs: ClassVar[list[str]] = ["swing_high", "swing_low", "trend", "bos"]
    reference = "Swing structure: a pivot high (low) is the extreme of 2n+1 bars and is confirmed n bars later, so it never repaints; trend +1 for higher highs and lows, -1 for lower, bos = +1/-1 on the bar whose close first breaks the last swing high/low"

    def warmup(self) -> int:
        return 2 * int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        h, lo, c = (
            df["high"].to_numpy(float),
            df["low"].to_numpy(float),
            df["close"].to_numpy(float),
        )
        N = len(c)
        sh, sl = np.full(N, np.nan), np.full(N, np.nan)
        trend, bos = np.zeros(N), np.zeros(N)
        highs: list[float] = []
        lows: list[float] = []
        cur_h = cur_l = np.nan
        for i in range(N):
            j = i - n
            if j >= n:
                if h[j] == h[j - n : i + 1].max() and h[j] > h[j - n : j].max():
                    highs.append(h[j])
                    cur_h = h[j]
                    bos_ready_h = True  # noqa: F841
                if lo[j] == lo[j - n : i + 1].min() and lo[j] < lo[j - n : j].min():
                    lows.append(lo[j])
                    cur_l = lo[j]
            sh[i], sl[i] = cur_h, cur_l
            if len(highs) >= 2 and len(lows) >= 2:
                trend[i] = (
                    1.0
                    if highs[-1] > highs[-2] and lows[-1] > lows[-2]
                    else (-1.0 if highs[-1] < highs[-2] and lows[-1] < lows[-2] else 0.0)
                )
            if i > 0:
                if not np.isnan(sh[i - 1]) and c[i] > sh[i - 1] >= c[i - 1]:
                    bos[i] = 1.0
                elif not np.isnan(sl[i - 1]) and c[i] < sl[i - 1] <= c[i - 1]:
                    bos[i] = -1.0
        out = _frame(df, {"swing_high": sh, "swing_low": sl, "trend": trend, "bos": bos})
        out.iloc[: self.warmup() - 1] = np.nan
        return out


class FibParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(3, ge=1)


@register_indicator
class FibRetrace(_Mixin, Indicator):
    id = "fib_retrace"
    params_model = FibParams
    outputs: ClassVar[list[str]] = ["retrace", "f382", "f618"]
    reference = "Fibonacci retracement of the leg between the last confirmed swing low and swing high: how far close has retraced (0 = at the leg's end, 1 = fully back) and the 38.2% / 61.8% price levels"

    def warmup(self) -> int:
        return 2 * int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        sw = SwingStructure(n=self.p.n).compute(df, ctx)
        hi, lo = sw["swing_high"], sw["swing_low"]
        # which pivot is the later one decides the leg direction
        h_pos = pd.Series(
            np.where(sw["swing_high"].ne(sw["swing_high"].shift()), np.arange(len(df)), np.nan),
            index=df.index,
        ).ffill()
        l_pos = pd.Series(
            np.where(sw["swing_low"].ne(sw["swing_low"].shift()), np.arange(len(df)), np.nan),
            index=df.index,
        ).ffill()
        up_leg = h_pos > l_pos
        rng = (hi - lo).where(hi > lo)
        c = df["close"]
        retr = pd.Series(np.where(up_leg, (hi - c) / rng, (c - lo) / rng), index=df.index)
        f382 = pd.Series(np.where(up_leg, hi - 0.382 * rng, lo + 0.382 * rng), index=df.index)
        f618 = pd.Series(np.where(up_leg, hi - 0.618 * rng, lo + 0.618 * rng), index=df.index)
        out = _frame(
            df,
            {
                "retrace": retr.where(rng.notna()),
                "f382": f382.where(rng.notna()),
                "f618": f618.where(rng.notna()),
            },
        )
        out.iloc[: self.warmup() - 1] = np.nan
        return out


@register_indicator
class ElderImpulse(_Mixin, Indicator):
    id = "elder_impulse"
    outputs: ClassVar[list[str]] = ["impulse"]
    reference = "Elder Impulse system: +1 when the EMA(13) and the MACD(12,26,9) histogram both rise, -1 when both fall, else 0"

    def warmup(self) -> int:
        return 36

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        c = df["close"].to_numpy(float)
        e13 = _math.ema(c, 13)
        macd = _math.ema(c, 12) - _math.ema(c, 26)
        hist = macd - _math.ema(np.nan_to_num(macd, nan=np.nan), 9)
        de, dh = np.diff(e13, prepend=np.nan), np.diff(hist, prepend=np.nan)
        out = np.where((de > 0) & (dh > 0), 1.0, np.where((de < 0) & (dh < 0), -1.0, 0.0))
        out[np.isnan(de) | np.isnan(dh)] = np.nan
        return _frame(df, {"impulse": out})


@register_indicator
class TdSetup(_Mixin, Indicator):
    id = "td_setup"
    outputs: ClassVar[list[str]] = ["buy_setup", "sell_setup"]
    reference = "TD Sequential setup (DeMark): consecutive closes below (buy) or above (sell) the close four bars earlier, counted 1 to 9; the countdown to 13 is not built"

    def warmup(self) -> int:
        return 5

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        c = df["close"].to_numpy(float)
        b, s = np.zeros(len(c)), np.zeros(len(c))
        for i in range(4, len(c)):
            b[i] = min(b[i - 1] + 1, 9) if c[i] < c[i - 4] else 0.0
            s[i] = min(s[i - 1] + 1, 9) if c[i] > c[i - 4] else 0.0
            if b[i - 1] == 9 and c[i] < c[i - 4]:
                b[i] = 1.0
            if s[i - 1] == 9 and c[i] > c[i - 4]:
                s[i] = 1.0
        return _frame(df, {"buy_setup": b, "sell_setup": s})


class MtfParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base: str = Field("1d", pattern="^(5m|15m|30m|1h|4h|1d)$")
    n: int = Field(20, ge=2)


@register_indicator
class MtfAgreement(_Mixin, Indicator):
    id = "mtf_agreement"
    params_model = MtfParams
    outputs: ClassVar[list[str]] = ["score"]
    reference = "Multi-timeframe agreement (Elder's triple screen as one number): mean sign of close minus SMA(n) on the bars' own timeframe and on the next coarser ones, higher bars used only once completed"

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        base = str(self.p.base)
        chain = {
            "5m": ["1h", "1d"],
            "15m": ["1h", "1d"],
            "30m": ["1h", "1d"],
            "1h": ["4h", "1d"],
            "4h": ["1d", "1w"],
            "1d": ["1w"],
        }[base]
        cal = ctx.calendar or "xnys"
        signs: list[pd.Series] = [
            pd.Series(
                np.sign(df["close"] - df["close"].rolling(int(self.p.n)).mean()), index=df.index
            )
        ]
        for tf in chain:
            if tf == "4h" and cal == "xnys":
                continue
            hb = resample_bars(df, cal, tf, base_tf=base)
            if hb.empty:
                signs.append(pd.Series(np.nan, index=df.index))
                continue
            al = htf_feature(
                df,
                hb,
                lambda h: pd.Series(
                    np.sign(h["close"] - h["close"].rolling(int(self.p.n)).mean()),
                    index=h.index,
                    name="s",
                ),
            )
            signs.append(al["s"])
        score = pd.concat(signs, axis=1).mean(axis=1, skipna=False)
        return _frame(df, {"score": score})


@register_indicator
class PocketPivot(_Mixin, Indicator):
    id = "pocket_pivot"
    outputs: ClassVar[list[str]] = ["pivot"]
    reference = "Pocket pivot (Morales & Kacher): an up day whose volume exceeds the largest down-day volume of the previous 10 days"

    def warmup(self) -> int:
        return 12

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        up = df["close"] > df["close"].shift(1)
        down_vol = df["volume"].where(df["close"] < df["close"].shift(1), 0.0)
        mx = down_vol.shift(1).rolling(10).max()
        return _frame(df, {"pivot": (up & (df["volume"] > mx)).astype(float)})


@register_indicator
class Vcp(_Mixin, Indicator):
    id = "vcp"
    params_model = n_params(3)
    outputs: ClassVar[list[str]] = ["contractions", "pivot", "last_low", "tightness"]
    reference = (
        "Volatility contraction pattern (Minervini): each pullback is a confirmed swing high and "
        "the next confirmed swing low (pivots confirmed n bars late, so nothing repaints); "
        "contractions = length of the run of strictly shrinking pullback depths ending at the "
        "latest pullback, pivot = the latest swing high, last_low = the latest contraction's "
        "low, tightness = 1 - last depth / first depth of the run"
    )
    styles: ClassVar[set[Style]] = {"swing", "position"}
    asset_classes: ClassVar[set] = {"equity", "etf_index"}  # type: ignore[type-arg]

    def warmup(self) -> int:
        return 2 * int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        h, lo = df["high"].to_numpy(float), df["low"].to_numpy(float)
        N = len(h)
        con, piv, low_, tight = (np.full(N, np.nan) for _ in range(4))
        pending: tuple[int, float] | None = None
        depths: list[float] = []
        cur_h = cur_l = np.nan
        for i in range(N):
            j = i - n
            if j >= n:
                if h[j] == h[j - n : i + 1].max() and h[j] > h[j - n : j].max():
                    cur_h = h[j]
                    if pending is None or h[j] > pending[1]:
                        pending = (j, h[j])
                if lo[j] == lo[j - n : i + 1].min() and lo[j] < lo[j - n : j].min():
                    if pending is not None and pending[0] < j:
                        depths.append((pending[1] - lo[j]) / pending[1])
                        cur_l = lo[j]
                        pending = None
            if j >= n:
                run = 0
                for k in range(len(depths) - 1, 0, -1):
                    if depths[k] < depths[k - 1]:
                        run += 1
                    else:
                        break
                con[i] = run
                piv[i], low_[i] = cur_h, cur_l
                if run >= 1:
                    tight[i] = 1.0 - depths[-1] / depths[-1 - run]
                elif depths:
                    tight[i] = 0.0
        return _frame(df, {"contractions": con, "pivot": piv, "last_low": low_, "tightness": tight})
