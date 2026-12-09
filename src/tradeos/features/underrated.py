"""`underrated` pack (subset, spec 6.2.2): Hurst, variance ratio, Choppiness, slope t-stat,
permutation entropy, distance from the 52-week high, Amihud illiquidity, Ulcer index.

Fractional differencing, FRAMA, Ehlers filters, KST, Elder Ray, Hilbert cycle, Corwin-Schultz
and residual momentum are deferred (see docs/BUILD_PLAN_W2.md).
"""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from tradeos.features import _math
from tradeos.features.base import Indicator, IndicatorContext, n_params, register_indicator


class HurstParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(128, ge=32)


@register_indicator
class Hurst(Indicator):
    id = "hurst"
    category = "statistical"
    pack = "underrated"
    params_model = HurstParams
    outputs: ClassVar[list[str]] = ["hurst"]
    reference = "Rescaled-range Hurst exponent over the last n log returns (scales 8..n, powers of two); above 0.5 trending, below mean-reverting"

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        r = np.log(df["close"]).diff().to_numpy()
        sizes = [s for s in (8, 16, 32, 64, 128, 256, 512) if s <= n]
        out = np.full(len(r), np.nan)
        for i in range(n, len(r)):
            w = r[i - n + 1 : i + 1]
            xs, ys = [], []
            for s in sizes:
                seg = w[: (n // s) * s].reshape(-1, s)
                dev = np.cumsum(seg - seg.mean(axis=1, keepdims=True), axis=1)
                rng = dev.max(axis=1) - dev.min(axis=1)
                sd = seg.std(axis=1)
                ok = sd > 0
                if ok.any():
                    xs.append(math.log(s))
                    ys.append(math.log(float(np.mean(rng[ok] / sd[ok]))))
            out[i] = np.polyfit(xs, ys, 1)[0] if len(xs) >= 2 else 0.5
        return pd.DataFrame({"hurst": out}, index=df.index)


class VrParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(252, ge=20)
    q: int = Field(5, ge=2)


@register_indicator
class VarianceRatio(Indicator):
    id = "variance_ratio"
    category = "statistical"
    pack = "underrated"
    params_model = VrParams
    outputs: ClassVar[list[str]] = ["vr"]
    reference = "Lo and MacKinlay: Var(q-day return) / (q * Var(1-day return)) over n bars; above 1 momentum, below 1 mean reversion; flat series gives 1"

    def warmup(self) -> int:
        return int(self.p.n) + int(self.p.q)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n, q = int(self.p.n), int(self.p.q)
        lc = np.log(df["close"])
        v1 = lc.diff().rolling(n, min_periods=n).var(ddof=1)
        vq = (lc - lc.shift(q)).rolling(n, min_periods=n).var(ddof=1)
        return pd.DataFrame({"vr": _math.safe_div(vq, q * v1, 1.0)}, index=df.index)


@register_indicator
class Choppiness(Indicator):
    id = "choppiness"
    category = "statistical"
    pack = "underrated"
    params_model = n_params(14)
    outputs: ClassVar[list[str]] = ["chop"]
    reference = "Dreiss: 100 * log10(sum TR(n) / (HH - LL)) / log10(n); high = sideways; a zero range gives 100"

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        tr = pd.Series(
            _math.true_range(df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()),
            index=df.index,
        )
        rng = df["high"].rolling(n, min_periods=n).max() - df["low"].rolling(n, min_periods=n).min()
        s = tr.rolling(n, min_periods=n).sum()
        ratio = _math.safe_div(s, rng, math.inf)
        chop = (100.0 * np.log10(ratio) / math.log10(n)).replace(np.inf, 100.0)
        return pd.DataFrame({"chop": chop.where(s.notna())}, index=df.index)


@register_indicator
class SlopeTStat(Indicator):
    id = "slope_tstat"
    category = "trend"
    pack = "underrated"
    params_model = n_params(63)
    outputs: ClassVar[list[str]] = ["tstat", "slope"]
    reference = "t-statistic of the OLS slope of log close on time over n bars (trend strength divided by noise); a perfect line gives a large t"

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        y = np.log(df["close"].to_numpy())
        t = np.arange(n, dtype=float)
        tc = t - t.mean()
        sxx = float((tc**2).sum())
        tstat, slope = np.full(len(y), np.nan), np.full(len(y), np.nan)
        if len(y) >= n:
            win = np.lib.stride_tricks.sliding_window_view(y, n)
            b = (win * tc).sum(axis=1) / sxx
            a = win.mean(axis=1) - b * t.mean()
            resid = win - (a[:, None] + b[:, None] * t[None, :])
            sse = (resid**2).sum(axis=1)
            se = np.sqrt(np.maximum(sse, 0.0) / (n - 2) / sxx)
            ts = np.where(se > 1e-14, b / np.where(se > 1e-14, se, 1.0), np.sign(b) * 1e6)
            tstat[n - 1 :], slope[n - 1 :] = ts, b
        return pd.DataFrame({"tstat": tstat, "slope": slope}, index=df.index)


class PeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(60, ge=10)
    order: int = Field(3, ge=2, le=5)


@register_indicator
class PermutationEntropy(Indicator):
    id = "perm_entropy"
    category = "statistical"
    pack = "underrated"
    params_model = PeParams
    outputs: ClassVar[list[str]] = ["pe"]
    reference = "Bandt and Pompe: normalised Shannon entropy of ordinal patterns of the last n closes; 0 = fully predictable, 1 = random"

    def warmup(self) -> int:
        return int(self.p.n) + int(self.p.order) - 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n, m = int(self.p.n), int(self.p.order)
        c = df["close"].to_numpy()
        out = np.full(len(c), np.nan)
        if len(c) >= m:
            win = np.lib.stride_tricks.sliding_window_view(c, m)
            ranks = np.argsort(np.argsort(win, axis=1, kind="stable"), axis=1, kind="stable")
            code = (ranks * (m ** np.arange(m))).sum(axis=1)  # one integer per pattern
            norm = math.log(math.factorial(m))
            for j in range(n - 1, len(code)):
                _, cnt = np.unique(code[j - n + 1 : j + 1], return_counts=True)
                p = cnt / cnt.sum()
                out[j + m - 1] = float(-(p * np.log(p)).sum() / norm)
        return pd.DataFrame({"pe": out}, index=df.index)


@register_indicator
class Dist52wHigh(Indicator):
    id = "dist_52w_high"
    category = "statistical"
    pack = "underrated"
    params_model = n_params(252)
    outputs: ClassVar[list[str]] = ["dist"]
    reference = "George and Hwang: close / highest high of the last n bars - 1 (0 at a new high, negative below it)"

    def warmup(self) -> int:
        return int(self.p.n)

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        hh = df["high"].rolling(int(self.p.n), min_periods=int(self.p.n)).max()
        return pd.DataFrame({"dist": df["close"] / hh - 1.0}, index=df.index)


@register_indicator
class Amihud(Indicator):
    id = "amihud"
    category = "volume"
    pack = "underrated"
    params_model = n_params(20)
    outputs: ClassVar[list[str]] = ["illiq"]
    reference = "Amihud illiquidity: mean of |return| / dollar volume over n bars, times 1e6; zero-volume bars add 0"
    volume_kind = "tick_ok"

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        dv = df["close"] * df["volume"]
        term = (
            (df["close"].pct_change().abs() / dv.where(dv > 0))
            .fillna(0.0)
            .where(df["close"].pct_change().notna())
        )
        return pd.DataFrame({"illiq": term.rolling(n, min_periods=n).mean() * 1e6}, index=df.index)


@register_indicator
class UlcerIndex(Indicator):
    id = "ulcer"
    category = "volatility"
    pack = "underrated"
    params_model = n_params(14)
    outputs: ClassVar[list[str]] = ["ulcer"]
    reference = (
        "Martin: sqrt(mean(percent drawdown from the n-bar high squared)); downside-only risk"
    )

    def warmup(self) -> int:
        return 2 * int(self.p.n) - 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        c = df["close"]
        dd = 100.0 * (c / c.rolling(n, min_periods=n).max() - 1.0)
        return pd.DataFrame(
            {"ulcer": np.sqrt((dd**2).rolling(n, min_periods=n).mean())}, index=df.index
        )
