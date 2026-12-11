"""Pack J, stocks (spec 6.2.7), market pack `equity`.

Built: relative strength against a benchmark (the sector ETF, or SPY) with Mansfield RS, earnings
effects from EDGAR 8-K dates (gap in ATR units, relative volume on the reaction bar, bars since
earnings, calendar days to the next announced date), FINRA short interest and days to cover,
insider buying clusters from Form 4 purchases, float turnover.
Deferred: the optional EDGAR fundamentals (Piotroski F-score, Altman Z, accruals, earnings and FCF
yield, revenue growth); they need XBRL financial statements dated by filing date (deviation 114).

Every context value is read through `features/_ctx.py`, so nothing is used before its
`available_from`. The data sources were never called live (see `data/market_context.py`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.core.enums import AssetClass
from yourtradinghelp.features import _math
from yourtradinghelp.features._ctx import asof_value, bar_close, get_series
from yourtradinghelp.features.base import (
    Category,
    Indicator,
    IndicatorContext,
    register_indicator,
)

PACK = "equity"
STOCK_CLASSES: set[AssetClass] = {"equity", "etf_index"}


def _frame(df: pd.DataFrame, cols: Mapping[str, object]) -> pd.DataFrame:
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()}, index=df.index)


class _Mixin:
    category: ClassVar[Category] = "context"
    pack: ClassVar[str] = PACK
    asset_classes: ClassVar[set[AssetClass]] = {"equity"}


class RsParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(60, ge=2)
    m: int = Field(260, ge=5)


@register_indicator
class RsSector(_Mixin, Indicator):
    id = "rs_sector"
    category = "momentum"
    inputs: ClassVar[set] = {"ohlcv", "benchmark"}  # type: ignore[type-arg]
    params_model = RsParams
    outputs: ClassVar[list[str]] = ["rs_line", "rs_ret", "mansfield"]
    reference = (
        "Relative strength against the benchmark (the sector ETF such as SMH for NVDA, else SPY): "
        "rs_line = close / benchmark close, rs_ret = n-bar return minus the benchmark's, "
        "mansfield = rs_line over its m-bar SMA minus 1 (Mansfield RS)"
    )
    asset_classes: ClassVar[set[AssetClass]] = STOCK_CLASSES

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        nan = np.full(len(df), np.nan)
        b = ctx.benchmark
        if b is None or b.empty:
            return _frame(df, {"rs_line": nan, "rs_ret": nan, "mansfield": nan})
        bc = b["close"].astype(float)
        bc = bc[~bc.index.duplicated(keep="last")].reindex(df.index).ffill(limit=3)
        c = df["close"].astype(float)
        line = c / bc
        n = int(self.p.n)
        ret = c.pct_change(n) - bc.pct_change(n)
        mans = line / line.rolling(int(self.p.m)).mean() - 1.0
        return _frame(df, {"rs_line": line, "rs_ret": ret, "mansfield": mans})


@register_indicator
class EarningsEffect(_Mixin, Indicator):
    id = "earnings_effect"
    category = "positioning"
    inputs: ClassVar[set] = {"ohlcv", "context"}  # type: ignore[type-arg]
    outputs: ClassVar[list[str]] = ["days_since", "gap_atr", "rvol", "days_to_next"]
    reference = (
        "Earnings from EDGAR 8-K item 2.02 (Bernard & Thomas, post-earnings drift): the reaction bar "
        "is the first bar opening after the release; gap_atr = (open - previous close) / ATR14 of "
        "the previous bar, rvol = reaction volume over its 20-bar mean, days_since in bars, "
        "days_to_next in calendar days to the next announced date known at the bar's close"
    )
    asset_classes: ClassVar[set[AssetClass]] = STOCK_CLASSES

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = len(df)
        out = {k: np.full(n, np.nan) for k in self.outputs}
        ev = get_series(ctx, "EVENT:earnings")
        if ev is None:
            return _frame(df, out)
        close_ts = bar_close(df)
        opens = pd.Series(pd.to_datetime(df.index, utc=True)).astype("datetime64[ns, UTC]")
        o_ns, c_ns = opens.to_numpy("datetime64[ns]"), close_ts.to_numpy("datetime64[ns]")
        atr = _math.atr_wilder(df, 14)
        o, c, v = (df[k].to_numpy(float) for k in ("open", "close", "volume"))
        vmean = pd.Series(v).shift(1).rolling(20, min_periods=10).mean().to_numpy()
        ts = (
            pd.to_datetime(ev["ts"], utc=True)
            .astype("datetime64[ns, UTC]")
            .to_numpy("datetime64[ns]")
        )
        av = (
            pd.to_datetime(ev["available_from"], utc=True)
            .astype("datetime64[ns, UTC]")
            .to_numpy("datetime64[ns]")
        )
        react = np.searchsorted(o_ns, ts, side="right")  # first bar opening after the release
        seen = np.searchsorted(c_ns, av, side="left")  # first bar closing once it was known
        eff = np.maximum(react, seen)
        gap = np.full(n, np.nan)
        rvol = np.full(n, np.nan)
        for r in react:
            if 1 <= r < n and np.isfinite(atr[r - 1]) and atr[r - 1] > 0:
                gap[r] = (o[r] - c[r - 1]) / atr[r - 1]
                rvol[r] = v[r] / vmean[r] if vmean[r] > 0 else np.nan
        # latest event visible at each bar: events sorted by their effective bar
        order = np.argsort(eff, kind="stable")
        eff_s, react_s = eff[order], react[order]
        pos = np.searchsorted(eff_s, np.arange(n), side="right") - 1
        have = (pos >= 0) & (react_s[np.clip(pos, 0, None)] < n)
        last_r = np.where(have, react_s[np.clip(pos, 0, None)], -1)
        idx = np.arange(n)
        ok = have & (last_r >= 0) & (last_r < n)
        out["days_since"][ok] = (idx - last_r)[ok]
        out["gap_atr"][ok] = gap[last_r[ok]]
        out["rvol"][ok] = rvol[last_r[ok]]
        # next announced date known at each bar's close (only dates still in the future)
        nxt = np.full(n, np.inf)
        for t_e, a_e in zip(ts, av, strict=True):
            m = (c_ns >= a_e) & (c_ns < t_e)
            days = (t_e - c_ns[m]) / np.timedelta64(1, "D")
            nxt[m] = np.minimum(nxt[m], days)
        out["days_to_next"] = np.where(np.isfinite(nxt), nxt, np.nan)
        return _frame(df, out)


@register_indicator
class ShortInterest(_Mixin, Indicator):
    id = "short_interest"
    category = "positioning"
    inputs: ClassVar[set] = {"ohlcv", "context"}  # type: ignore[type-arg]
    outputs: ClassVar[list[str]] = ["short_interest", "days_to_cover"]
    reference = (
        "FINRA short interest (twice a month): shares short and days to cover, used only from the "
        "publication date (settlement + 8 days); days to cover falls back to shares short over the "
        "20-bar mean volume when the file has none"
    )
    asset_classes: ClassVar[set[AssetClass]] = {"equity"}

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        si = asof_value(df, ctx, "SI")
        dtc = asof_value(df, ctx, "DTC")
        avgv = df["volume"].astype(float).rolling(20, min_periods=10).mean().to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            est = np.where(avgv > 0, si / avgv, np.nan)
        return _frame(
            df, {"short_interest": si, "days_to_cover": np.where(np.isnan(dtc), est, dtc)}
        )


class InsiderParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    days: int = Field(90, ge=1)


@register_indicator
class InsiderBuying(_Mixin, Indicator):
    id = "insider_buying"
    category = "positioning"
    inputs: ClassVar[set] = {"ohlcv", "context"}  # type: ignore[type-arg]
    params_model = InsiderParams
    outputs: ClassVar[list[str]] = ["buy_count", "buy_value"]
    reference = (
        "SEC Form 4 open-market purchases (code P) filed in the last `days` calendar days: the "
        "number of purchases and their dollar value, counted from each filing's acceptance time"
    )
    asset_classes: ClassVar[set[AssetClass]] = {"equity"}

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = len(df)
        ev = get_series(ctx, "EVENT:insider_buy")
        if ev is None:
            return _frame(df, {"buy_count": np.zeros(n), "buy_value": np.zeros(n)})
        c = bar_close(df).to_numpy("datetime64[ns]")
        av = (
            pd.to_datetime(ev["available_from"], utc=True)
            .astype("datetime64[ns, UTC]")
            .to_numpy("datetime64[ns]")
        )
        val = ev["value"].to_numpy(float)
        cum = np.concatenate([[0.0], np.cumsum(val)])
        hi = np.searchsorted(av, c, side="right")
        lo = np.searchsorted(av, c - np.timedelta64(int(self.p.days), "D"), side="right")
        return _frame(df, {"buy_count": hi - lo, "buy_value": cum[hi] - cum[lo]})


@register_indicator
class FloatTurnover(_Mixin, Indicator):
    id = "float_turnover"
    category = "volume"
    inputs: ClassVar[set] = {"ohlcv", "context"}  # type: ignore[type-arg]
    outputs: ClassVar[list[str]] = ["turnover"]
    reference = (
        "Float turnover = volume over free float shares (context series FLOAT, as known at the "
        "bar's close); NaN without share counts"
    )
    asset_classes: ClassVar[set[AssetClass]] = {"equity"}

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        fl = asof_value(df, ctx, "FLOAT")
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(fl > 0, df["volume"].to_numpy(float) / fl, np.nan)
        return _frame(df, {"turnover": t})
