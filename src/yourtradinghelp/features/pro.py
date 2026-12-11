"""`pro` pack (spec 6.2.2): adaptive MAs, Kalman trend, OHLC vol estimators, EWMA vol,
RVOL, rolling and anchored VWAP, volume profile, relative strength, vol-scaled TSMOM.

Every indicator is causal: row t uses rows <= t. Benchmark-dependent ones read
`ctx.benchmark` aligned to the bars' index (forward-filled), never anything after t.
"""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.features import _math
from yourtradinghelp.features.base import (
    Indicator,
    IndicatorContext,
    IndicatorError,
    n_params,
    register_indicator,
)

LN2 = math.log(2.0)


class KamaParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(10, ge=2)
    fast: int = Field(2, ge=1)
    slow: int = Field(30, ge=2)


@register_indicator
class KAMA(Indicator):
    id = "kama"
    category = "trend"
    pack = "pro"
    params_model = KamaParams
    outputs: ClassVar[list[str]] = ["kama", "er"]
    reference = "Kaufman adaptive MA; ER = |net change n| / sum |changes|, seeded with the close before the first ER"

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        c = df["close"].to_numpy()
        change = np.abs(np.diff(c, prepend=np.nan))
        vol = pd.Series(change).rolling(n, min_periods=n).sum().to_numpy()
        net = np.abs(c - pd.Series(c).shift(n).to_numpy())
        er = np.where(vol > 0, net / np.where(vol > 0, vol, 1.0), 0.0)
        er = np.where(np.isnan(vol) | np.isnan(net), np.nan, er)
        f, s = 2.0 / (self.p.fast + 1), 2.0 / (self.p.slow + 1)
        sc = (er * (f - s) + s) ** 2
        k = np.full(len(c), np.nan)
        if len(c) > n:
            k[n] = c[n - 1] + sc[n] * (c[n] - c[n - 1])
            for i in range(n + 1, len(c)):
                k[i] = k[i - 1] + sc[i] * (c[i] - k[i - 1])
        return pd.DataFrame({"kama": k, "er": er}, index=df.index)


def _wma(x: np.ndarray, n: int) -> np.ndarray:
    w = np.arange(1, n + 1, dtype=float)
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        win = np.lib.stride_tricks.sliding_window_view(x, n)
        out[n - 1 :] = (win * w).sum(axis=1) / w.sum()
    return out


@register_indicator
class HullMA(Indicator):
    id = "hma"
    category = "trend"
    pack = "pro"
    params_model = n_params(21)
    outputs: ClassVar[list[str]] = ["hma"]
    reference = "Alan Hull: WMA(2*WMA(n/2) - WMA(n), sqrt(n))"

    def warmup(self) -> int:
        n = int(self.p.n)
        return n + max(1, math.isqrt(n)) - 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        c = df["close"].to_numpy()
        raw = 2 * _wma(c, max(1, n // 2)) - _wma(c, n)
        first = int(np.flatnonzero(~np.isnan(raw))[0]) if (~np.isnan(raw)).any() else len(c)
        out = np.full(len(c), np.nan)
        m = max(1, math.isqrt(n))
        if first < len(c):
            out[first:] = _wma(raw[first:], m)
        return pd.DataFrame({"hma": out}, index=df.index)


class KalmanParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    q_level: float = Field(1e-4, gt=0)  # process noise as a fraction of price^2
    q_slope: float = Field(1e-6, gt=0)
    r: float = Field(1e-3, gt=0)  # observation noise as a fraction of price^2


@register_indicator
class KalmanTrend(Indicator):
    id = "kalman_trend"
    category = "trend"
    pack = "pro"
    params_model = KalmanParams
    outputs: ClassVar[list[str]] = ["level", "slope", "band"]
    reference = "Local linear trend Kalman filter (filtered, not smoothed); band = one filtered std of the level"

    def warmup(self) -> int:
        return 20  # let the initial covariance wash out

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        y = df["close"].to_numpy()
        n = len(y)
        lvl, slp, band = (np.full(n, np.nan) for _ in range(3))
        if n:
            scale = y[0] ** 2
            q = np.diag([self.p.q_level * scale, self.p.q_slope * scale])
            r = self.p.r * scale
            f = np.array([[1.0, 1.0], [0.0, 1.0]])
            x = np.array([y[0], 0.0])
            p = np.diag([r, r])
            lvl[0], slp[0], band[0] = x[0], x[1], math.sqrt(p[0, 0])
            for i in range(1, n):
                x = f @ x
                p = f @ p @ f.T + q
                s = p[0, 0] + r
                k = p[:, 0] / s
                x = x + k * (y[i] - x[0])
                p = p - np.outer(k, p[0, :])
                lvl[i], slp[i], band[i] = x[0], x[1], math.sqrt(max(p[0, 0], 0.0))
        return pd.DataFrame({"level": lvl, "slope": slp, "band": band}, index=df.index)


class VolParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(20, ge=2)
    periods: int = Field(252, ge=1)


def _roll_mean(s: pd.Series | np.ndarray, n: int) -> pd.Series:
    return pd.Series(s).rolling(n, min_periods=n).mean()


def _ann(var: pd.Series, periods: int) -> pd.Series:
    return pd.Series(np.sqrt(var.clip(lower=0.0) * periods), index=var.index)


@register_indicator
class Parkinson(Indicator):
    id = "parkinson"
    category = "volatility"
    pack = "pro"
    params_model = VolParams
    outputs: ClassVar[list[str]] = ["vol"]
    reference = "Parkinson (1980) high-low range volatility, annualised"

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        hl = np.log(df["high"] / df["low"]) ** 2
        return pd.DataFrame(
            {"vol": _ann(_roll_mean(hl, self.p.n) / (4 * LN2), self.p.periods)}, index=df.index
        )


@register_indicator
class GarmanKlass(Indicator):
    id = "garman_klass"
    category = "volatility"
    pack = "pro"
    params_model = VolParams
    outputs: ClassVar[list[str]] = ["vol"]
    reference = "Garman and Klass (1980) OHLC volatility, annualised"

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        t = (
            0.5 * np.log(df["high"] / df["low"]) ** 2
            - (2 * LN2 - 1) * np.log(df["close"] / df["open"]) ** 2
        )
        return pd.DataFrame({"vol": _ann(_roll_mean(t, self.p.n), self.p.periods)}, index=df.index)


def _rs_term(df: pd.DataFrame) -> pd.Series:
    h, lo, o, c = (np.log(df[k]) for k in ("high", "low", "open", "close"))
    return pd.Series((h - c) * (h - o) + (lo - c) * (lo - o), index=df.index)


@register_indicator
class RogersSatchell(Indicator):
    id = "rogers_satchell"
    category = "volatility"
    pack = "pro"
    params_model = VolParams
    outputs: ClassVar[list[str]] = ["vol"]
    reference = "Rogers and Satchell (1991), drift-independent OHLC volatility, annualised"

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        return pd.DataFrame(
            {"vol": _ann(_roll_mean(_rs_term(df), self.p.n), self.p.periods)}, index=df.index
        )


@register_indicator
class YangZhang(Indicator):
    id = "yang_zhang"
    category = "volatility"
    pack = "pro"
    params_model = VolParams
    outputs: ClassVar[list[str]] = ["vol"]
    reference = "Yang and Zhang (2000): overnight + open-close + Rogers-Satchell; default vol for regime and sizing"

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        on = pd.Series(np.log(df["open"] / df["close"].shift(1)), index=df.index)
        oc = pd.Series(np.log(df["close"] / df["open"]), index=df.index)
        var_o = on.rolling(n, min_periods=n).var(ddof=1)
        var_c = oc.rolling(n, min_periods=n).var(ddof=1)
        var_rs = _roll_mean(_rs_term(df), n)
        k = 0.34 / (1.34 + (n + 1) / (n - 1))
        return pd.DataFrame(
            {"vol": _ann(var_o + k * var_c + (1 - k) * var_rs, self.p.periods)}, index=df.index
        )


class EwmaParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lam: float = Field(0.94, gt=0, lt=1)
    periods: int = Field(252, ge=1)


@register_indicator
class EwmaVol(Indicator):
    id = "ewma_vol"
    category = "volatility"
    pack = "pro"
    params_model = EwmaParams
    outputs: ClassVar[list[str]] = ["vol"]
    reference = "RiskMetrics EWMA volatility; variance seeded with the first squared return"

    def warmup(self) -> int:
        return 2

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        r = np.log(df["close"]).diff().to_numpy()
        var = np.full(len(r), np.nan)
        if len(r) > 1:
            var[1] = r[1] ** 2
            for i in range(2, len(r)):
                var[i] = self.p.lam * var[i - 1] + (1 - self.p.lam) * r[i] ** 2
        return pd.DataFrame({"vol": np.sqrt(var * self.p.periods)}, index=df.index)


@register_indicator
class RVOL(Indicator):
    id = "rvol"
    category = "volume"
    pack = "pro"
    params_model = n_params(20)
    outputs: ClassVar[list[str]] = ["rvol"]
    reference = "Relative volume: volume / mean volume of the previous n bars (current bar excluded); no history volume gives 1"
    volume_kind = "tick_ok"

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        base = df["volume"].shift(1).rolling(n, min_periods=n).mean()
        return pd.DataFrame({"rvol": _math.safe_div(df["volume"], base, 1.0)}, index=df.index)


@register_indicator
class RollingVWAP(Indicator):
    id = "rolling_vwap"
    category = "volume"
    pack = "pro"
    params_model = n_params(20)
    outputs: ClassVar[list[str]] = ["vwap", "dist"]
    reference = "Rolling volume-weighted typical price over n bars; dist = close / vwap - 1; zero volume falls back to the mean typical price"
    volume_kind = "tick_ok"

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        tp = (df["high"] + df["low"] + df["close"]) / 3.0
        pv = (tp * df["volume"]).rolling(n, min_periods=n).sum()
        v = df["volume"].rolling(n, min_periods=n).sum()
        vwap = (pv / v.where(v > 0)).where(v > 0, tp.rolling(n, min_periods=n).mean())
        return pd.DataFrame({"vwap": vwap, "dist": df["close"] / vwap - 1.0}, index=df.index)


class AvwapParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    swing: int = Field(5, ge=1)  # bars on each side that confirm a swing low
    lookback: int = Field(252, ge=2)


@register_indicator
class AnchoredVWAP(Indicator):
    id = "anchored_vwap"
    category = "volume"
    pack = "pro"
    params_model = AvwapParams
    outputs: ClassVar[list[str]] = ["year_start", "high52", "swing_low"]
    reference = "Anchored VWAP (Brian Shannon) from the year start, the trailing 52-week high and the last confirmed swing low"
    volume_kind = "tick_ok"

    def warmup(self) -> int:
        return int(self.p.lookback)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n, s, lb = len(df), int(self.p.swing), int(self.p.lookback)
        tp = ((df["high"] + df["low"] + df["close"]) / 3.0).to_numpy()
        v = df["volume"].to_numpy()
        cpv = np.concatenate([[0.0], np.cumsum(tp * v)])
        cv = np.concatenate([[0.0], np.cumsum(v)])

        def avwap(anchor: np.ndarray) -> np.ndarray:
            idx = np.arange(n)
            num = cpv[idx + 1] - cpv[anchor]
            den = cv[idx + 1] - cv[anchor]
            fallback = tp[idx]
            return np.where(den > 0, num / np.where(den > 0, den, 1.0), fallback)

        years = pd.DatetimeIndex(df.index).year.to_numpy()
        first_of_year = np.zeros(n, dtype=int)
        for i in range(1, n):
            first_of_year[i] = i if years[i] != years[i - 1] else first_of_year[i - 1]
        high = df["high"].to_numpy()
        high_anchor = np.zeros(n, dtype=int)
        for i in range(n):
            lo = max(0, i - lb + 1)
            high_anchor[i] = lo + int(np.argmax(high[lo : i + 1]))  # earliest max in window
        low = df["low"].to_numpy()
        swing_anchor = np.zeros(n, dtype=int)
        cur = 0
        for i in range(n):
            j = i - s  # candidate pivot, confirmed only once s later bars exist
            if j >= s:
                w = low[j - s : j + s + 1]
                if low[j] == w.min() and (w == low[j]).sum() == 1:
                    cur = j
            swing_anchor[i] = cur
        out = pd.DataFrame(
            {
                "year_start": avwap(first_of_year),
                "high52": avwap(high_anchor),
                "swing_low": avwap(swing_anchor),
            },
            index=df.index,
        )
        return out


class ProfileParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(60, ge=2)
    bins: int = Field(24, ge=4)
    value_area: float = Field(0.7, gt=0, lt=1)


@register_indicator
class VolumeProfile(Indicator):
    id = "volume_profile"
    category = "volume"
    pack = "pro"
    params_model = ProfileParams
    outputs: ClassVar[list[str]] = ["poc", "vah", "val"]
    reference = "Volume profile over n bars: each bar's volume spread evenly over its high-low range (an approximation)"
    volume_kind = "tick_ok"

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n, nb = int(self.p.n), int(self.p.bins)
        h, lo, v = (df[k].to_numpy() for k in ("high", "low", "volume"))
        poc, vah, val = (np.full(len(df), np.nan) for _ in range(3))
        for i in range(n - 1, len(df)):
            hh, ll, vv = h[i - n + 1 : i + 1], lo[i - n + 1 : i + 1], v[i - n + 1 : i + 1]
            top, bot = hh.max(), ll.min()
            if top <= bot:
                poc[i] = vah[i] = val[i] = top
                continue
            edges = np.linspace(bot, top, nb + 1)
            lo_e, hi_e = edges[:-1], edges[1:]
            overlap = np.clip(
                np.minimum(hh[:, None], hi_e[None, :]) - np.maximum(ll[:, None], lo_e[None, :]),
                0,
                None,
            )
            rng = np.where(hh - ll > 0, hh - ll, 1.0)
            share = np.where(
                (hh - ll)[:, None] > 0,
                overlap / rng[:, None],
                (hi_e[None, :] > hh[:, None]) & (lo_e[None, :] <= hh[:, None]),
            )
            prof = (share * vv[:, None]).sum(axis=0)
            k = int(np.argmax(prof))
            lo_i = hi_i = k
            tot, acc = prof.sum(), prof[k]
            while acc < self.p.value_area * tot and (lo_i > 0 or hi_i < nb - 1):
                up = prof[hi_i + 1] if hi_i < nb - 1 else -1.0
                dn = prof[lo_i - 1] if lo_i > 0 else -1.0
                if up >= dn:
                    hi_i += 1
                    acc += up
                else:
                    lo_i -= 1
                    acc += dn
            poc[i], vah[i], val[i] = (edges[k] + edges[k + 1]) / 2, edges[hi_i + 1], edges[lo_i]
        return pd.DataFrame({"poc": poc, "vah": vah, "val": val}, index=df.index)


def _bench_close(df: pd.DataFrame, ctx: IndicatorContext) -> pd.Series:
    if ctx.benchmark is None:
        raise IndicatorError("this indicator needs a benchmark (ctx.benchmark)")
    b = ctx.benchmark["close"]
    return b.reindex(df.index.union(b.index)).ffill().reindex(df.index)


class RsParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(252, ge=2)  # Mansfield smoothing window in bars (52 weeks on daily bars)


@register_indicator
class RelativeStrength(Indicator):
    id = "rs_line"
    category = "statistical"
    pack = "pro"
    inputs: ClassVar[set] = {"ohlcv", "benchmark"}  # type: ignore[type-arg]
    params_model = RsParams
    outputs: ClassVar[list[str]] = ["rs", "mansfield"]
    reference = "Relative strength line (close / benchmark close) and Mansfield RS = (RS / SMA(RS, n) - 1) * 100 (Weinstein)"

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        rs = df["close"] / _bench_close(df, ctx)
        n = int(self.p.n)
        return pd.DataFrame(
            {"rs": rs, "mansfield": (rs / rs.rolling(n, min_periods=n).mean() - 1.0) * 100.0},
            index=df.index,
        )


@register_indicator
class VolScaledTSMOM(Indicator):
    id = "tsmom"
    category = "statistical"
    pack = "pro"
    params_model = n_params(252, "lookback")
    outputs: ClassVar[list[str]] = ["mom", "vol", "score"]
    reference = "Moskowitz, Ooi and Pedersen: return from t-lookback to t-21 (skip the last month), vol = annualised std of daily returns, score = mom / vol"

    def warmup(self) -> int:
        return int(self.p.lookback) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        lb = int(self.p.lookback)
        c = df["close"]
        mom = c.shift(21) / c.shift(lb) - 1.0
        vol = np.log(c).diff().rolling(lb, min_periods=lb).std(ddof=1) * math.sqrt(252)
        return pd.DataFrame(
            {"mom": mom, "vol": vol, "score": _math.safe_div(mom, vol, 0.0)}, index=df.index
        )
