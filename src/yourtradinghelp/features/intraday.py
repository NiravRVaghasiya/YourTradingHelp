"""Pack G, intraday and session (spec 6.2.7), style pack `intraday`.

Built: session VWAP with 1/2/3 sigma bands, opening range (5/15/30 min), initial balance and its
extensions, previous day and week levels, pivot points (classic, Fibonacci, Woodie, Camarilla),
gap and gap-fill, time-of-day relative volume, realised volatility / bipower variation / jump
flag, bulk volume classification, overnight vs intraday return, overnight + first 30 minutes,
Asia / London / New York session ranges, time context, spread-to-ATR and the EMA ribbon.
RSI(7) and Stochastic(5,3,3) are the core `rsi` and `stoch` indicators with those parameters.
Deferred: pre-market high/low and volume (needs extended-hours data) and market profile / TPO.

Every indicator works inside a **session** (the profile calendar's daily bar, via
`clock.session_keys`) and only uses bars up to the current one. The calendar comes from
`IndicatorContext.calendar` (XNYS when absent, so daily bars are one-bar sessions).
Values that are not defined yet (before the opening range has closed, say) are NaN.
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

PACK = "intraday"


class Sess:
    """Session grouping of a bars frame: date key, minutes since the session open and its close."""

    def __init__(self, df: pd.DataFrame, ctx: IndicatorContext) -> None:
        if "close_ts" not in df.columns:
            raise IndicatorError("session indicators need the close_ts column")
        cal = ctx.calendar or "xnys"
        idx = pd.DatetimeIndex(df.index)
        self.index = idx
        self.cal = cal
        self.key = pd.Series(clock.session_keys(cal, idx), index=idx)
        self.close_ts = pd.to_datetime(df["close_ts"], utc=True)
        dates = self.key.unique()
        opens: dict[pd.Timestamp, pd.Timestamp] = {}
        closes: dict[pd.Timestamp, pd.Timestamp] = {}
        for d in dates:
            if clock.is_session_day(cal, d.date()):
                o, c = clock.daily_bounds(cal, d.date())
                opens[d], closes[d] = pd.Timestamp(o), pd.Timestamp(c)
        self.open = pd.to_datetime(self.key.map(opens), utc=True)
        self.close = pd.to_datetime(self.key.map(closes), utc=True)
        self.elapsed_min = (self.close_ts - self.open).dt.total_seconds().div(60.0)
        self.g = self.key.groupby(self.key)

    def group(self, s: pd.Series) -> Any:
        return s.groupby(self.key)

    def per_session(self, s: pd.Series, how: str) -> pd.Series:
        """Aggregate `s` per session and map the value back to every bar of that session."""
        return pd.Series(self.group(s).transform(how))

    def prev_session(self, agg: pd.Series) -> pd.Series:
        """Per-session aggregate (indexed by session date) -> previous session's value per bar."""
        shifted = agg.shift(1)
        return pd.Series(self.key.map(shifted).to_numpy(), index=self.index)


def _frame(df: pd.DataFrame, cols: Mapping[str, Any]) -> pd.DataFrame:
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()}, index=df.index)


class _NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Mixin:
    category: ClassVar[Category] = "session"
    pack: ClassVar[str] = PACK
    styles: ClassVar[set[Style]] = {"day", "scalp", "swing"}
    needs_session: ClassVar[bool] = True


@register_indicator
class SessionVwap(_Mixin, Indicator):
    id = "session_vwap"
    outputs: ClassVar[list[str]] = [
        "vwap", "upper1", "lower1", "upper2", "lower2", "upper3", "lower3", "z",
    ]  # fmt: skip
    reference = "Session VWAP with volume-weighted standard deviation bands at 1, 2 and 3 sigma; z is the distance from VWAP in sigmas"
    volume_kind = "tick_ok"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        s = Sess(df, ctx)
        p = (df["high"] + df["low"] + df["close"]) / 3.0
        w = df["volume"].astype(float) + 1e-9
        cw = s.group(w).cumsum()
        vwap = s.group(p * w).cumsum() / cw
        var = (s.group(p * p * w).cumsum() / cw - vwap**2).clip(lower=0.0)
        sd = np.sqrt(var)
        z = ((df["close"] - vwap) / sd.where(sd > 0)).fillna(0.0)
        cols = {"vwap": vwap}
        for k in (1, 2, 3):
            cols[f"upper{k}"], cols[f"lower{k}"] = vwap + k * sd, vwap - k * sd
        cols["z"] = z
        return _frame(df, cols)


class MinutesParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    minutes: int = Field(15, ge=1)


@register_indicator
class OpeningRange(_Mixin, Indicator):
    id = "opening_range"
    params_model = MinutesParams
    outputs: ClassVar[list[str]] = ["high", "low", "dist"]
    reference = "Opening range (Crabel): high and low of the first `minutes` of the session (NaN until it has closed); dist = close beyond the range, 0 inside"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        s = Sess(df, ctx)
        m = float(self.p.minutes)
        inside = s.elapsed_min <= m + 1e-9
        hi = s.group(df["high"].where(inside)).cummax().groupby(s.key).ffill()
        lo = s.group(df["low"].where(inside)).cummin().groupby(s.key).ffill()
        done = s.elapsed_min >= m - 1e-9
        hi, lo = hi.where(done), lo.where(done)
        dist = np.where(
            df["close"] > hi, df["close"] - hi, np.where(df["close"] < lo, df["close"] - lo, 0.0)
        )
        dist_s = pd.Series(dist, index=df.index).where(hi.notna())
        return _frame(df, {"high": hi, "low": lo, "dist": dist_s})


@register_indicator
class InitialBalance(_Mixin, Indicator):
    id = "initial_balance"
    outputs: ClassVar[list[str]] = ["high", "low", "range", "ext"]
    reference = "Initial balance (Steidlmayer): range of the first 60 minutes; ext = breakout distance in multiples of the range (positive above, negative below, 0 inside)"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        s = Sess(df, ctx)
        inside = s.elapsed_min <= 60.0 + 1e-9
        done = s.elapsed_min >= 60.0 - 1e-9
        hi = s.group(df["high"].where(inside)).cummax().groupby(s.key).ffill().where(done)
        lo = s.group(df["low"].where(inside)).cummin().groupby(s.key).ffill().where(done)
        rng = (hi - lo).where(lambda x: x > 0)
        ext = np.where(
            df["close"] > hi,
            (df["close"] - hi) / rng,
            np.where(df["close"] < lo, (df["close"] - lo) / rng, 0.0),
        )
        ext_s = pd.Series(ext, index=df.index).where(rng.notna())
        return _frame(df, {"high": hi, "low": lo, "range": rng, "ext": ext_s})


@register_indicator
class PrevLevels(_Mixin, Indicator):
    id = "prev_levels"
    outputs: ClassVar[list[str]] = ["day_high", "day_low", "day_close", "week_high", "week_low"]
    reference = "Previous session high, low and close, and previous week's high and low (a week is the ISO week of the session date)"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        s = Sess(df, ctx)
        day = pd.DataFrame(
            {
                "h": s.group(df["high"]).max(),
                "l": s.group(df["low"]).min(),
                "c": s.group(df["close"]).last(),
            }
        )
        day = day.groupby(level=0).first()
        wk = pd.DatetimeIndex(day.index).to_period("W")
        week = pd.DataFrame({"h": day["h"].groupby(wk).max(), "l": day["l"].groupby(wk).min()})
        prev_week = week.shift(1)
        keywk = pd.Series(s.key.dt.to_period("W").to_numpy(), index=df.index)
        return _frame(
            df,
            {
                "day_high": s.prev_session(day["h"]), "day_low": s.prev_session(day["l"]),
                "day_close": s.prev_session(day["c"]),
                "week_high": keywk.map(prev_week["h"]), "week_low": keywk.map(prev_week["l"]),
            },
        )  # fmt: skip


class PivotParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str = Field("classic", pattern="^(classic|fibonacci|woodie|camarilla)$")


@register_indicator
class Pivots(_Mixin, Indicator):
    id = "pivots"
    params_model = PivotParams
    outputs: ClassVar[list[str]] = ["pp", "r1", "s1", "r2", "s2"]
    reference = "Pivot points from the previous session: classic, Fibonacci, Woodie (Woodie weights the close twice) or Camarilla (Nick Scott)"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        lv = PrevLevels().compute(df, ctx)
        h, lo, c = lv["day_high"], lv["day_low"], lv["day_close"]
        r = h - lo
        kind = self.p.kind
        if kind == "classic":
            pp = (h + lo + c) / 3
            cols = {"pp": pp, "r1": 2 * pp - lo, "s1": 2 * pp - h, "r2": pp + r, "s2": pp - r}
        elif kind == "fibonacci":
            pp = (h + lo + c) / 3
            cols = {
                "pp": pp,
                "r1": pp + 0.382 * r,
                "s1": pp - 0.382 * r,
                "r2": pp + 0.618 * r,
                "s2": pp - 0.618 * r,
            }
        elif kind == "woodie":
            pp = (h + lo + 2 * c) / 4
            cols = {"pp": pp, "r1": 2 * pp - lo, "s1": 2 * pp - h, "r2": pp + r, "s2": pp - r}
        else:
            pp = (h + lo + c) / 3
            cols = {
                "pp": pp,
                "r1": c + r * 1.1 / 12,
                "s1": c - r * 1.1 / 12,
                "r2": c + r * 1.1 / 6,
                "s2": c - r * 1.1 / 6,
            }
        return _frame(df, cols)


@register_indicator
class Gap(_Mixin, Indicator):
    id = "gap"
    outputs: ClassVar[list[str]] = ["gap_pct", "filled"]
    reference = "Opening gap in percent versus the previous session's close, and whether price has traded back to that close during the session"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        s = Sess(df, ctx)
        prev_close = s.prev_session(s.group(df["close"]).last().groupby(level=0).first())
        first_open = s.group(df["open"]).transform("first")
        gap = (first_open / prev_close - 1.0) * 100.0
        hit = (df["low"] <= prev_close) & (df["high"] >= prev_close)
        filled = s.group(hit.astype(float)).cummax().where(prev_close.notna())
        return _frame(df, {"gap_pct": gap, "filled": filled})


class RvolParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    days: int = Field(20, ge=2)


@register_indicator
class TimeOfDayRvol(_Mixin, Indicator):
    id = "tod_rvol"
    params_model = RvolParams
    outputs: ClassVar[list[str]] = ["rvol"]
    reference = "Time-of-day relative volume: volume now over its mean at the same minute of the session in the previous `days` sessions (needs 5 of them)"
    volume_kind = "tick_ok"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        s = Sess(df, ctx)
        slot = s.elapsed_min.round().astype("Int64")
        v = df["volume"].astype(float)
        past = v.groupby(slot).transform(
            lambda x: x.shift(1).rolling(int(self.p.days), min_periods=5).mean()
        )
        return _frame(df, {"rvol": v / past.where(past > 0)})


@register_indicator
class IntradayVol(_Mixin, Indicator):
    id = "intraday_vol"
    outputs: ClassVar[list[str]] = ["rv", "bv", "jump"]
    reference = "Session-to-date realised variance, bipower variation (Barndorff-Nielsen & Shephard) and a jump flag (1 when RV exceeds 1.5 x BV)"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        s = Sess(df, ctx)
        r = np.log(df["close"]).groupby(s.key).diff()
        rv = s.group(r**2).cumsum()
        bv = s.group(r.abs() * r.abs().groupby(s.key).shift(1)).cumsum() * (np.pi / 2.0)
        jump = ((rv > 1.5 * bv) & (bv > 0)).astype(float).where(bv.notna())
        return _frame(df, {"rv": rv, "bv": bv, "jump": jump})


class BvcParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(20, ge=5)


@register_indicator
class BulkVolume(_Mixin, Indicator):
    id = "bvc"
    params_model = BvcParams
    outputs: ClassVar[list[str]] = ["buy", "sell", "imbalance"]
    reference = "Bulk volume classification (Easley, Lopez de Prado, O'Hara): buy share of volume = normal CDF of the bar return over its rolling standard deviation"
    volume_kind = "tick_ok"

    def warmup(self) -> int:
        return int(self.p.n) + 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        from scipy.special import ndtr  # lazy: engine_main preloads it off the start-up path

        r = df["close"].pct_change()
        sd = r.rolling(int(self.p.n)).std()
        share = pd.Series(ndtr((r / sd.where(sd > 0)).to_numpy()), index=df.index).where(
            sd > 0, 0.5
        )
        v = df["volume"].astype(float)
        out = _frame(df, {"buy": v * share, "sell": v * (1 - share), "imbalance": 2 * share - 1})
        out.iloc[: self.warmup() - 1] = np.nan
        return out


@register_indicator
class OvernightSplit(_Mixin, Indicator):
    id = "overnight_split"
    outputs: ClassVar[list[str]] = ["overnight", "intraday"]
    reference = "Overnight return (first open over the previous close) and the session's return so far (Lou, Polk & Skouras)"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        s = Sess(df, ctx)
        prev_close = s.prev_session(s.group(df["close"]).last().groupby(level=0).first())
        first_open = s.group(df["open"]).transform("first")
        return _frame(
            df,
            {
                "overnight": first_open / prev_close - 1.0,
                "intraday": df["close"] / first_open - 1.0,
            },
        )


@register_indicator
class OvernightFirst30(_Mixin, Indicator):
    id = "overnight_first30"
    outputs: ClassVar[list[str]] = ["overnight", "first30", "signal"]
    reference = "Overnight return plus the first 30 minutes (Gao, Han, Li & Zhou, market intraday momentum); NaN until the first 30 minutes have closed"
    styles: ClassVar[set] = {"day"}  # type: ignore[type-arg]

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        s = Sess(df, ctx)
        prev_close = s.prev_session(s.group(df["close"]).last().groupby(level=0).first())
        first_open = s.group(df["open"]).transform("first")
        at30 = df["close"].where((s.elapsed_min - 30.0).abs() < 1e-6)
        c30 = s.group(at30).transform("max")  # the close of the bar that ends at minute 30
        c30 = c30.where(s.elapsed_min >= 30.0 - 1e-6)
        on = first_open / prev_close - 1.0
        f30 = c30 / first_open - 1.0
        return _frame(df, {"overnight": on, "first30": f30, "signal": on + f30})


class SessionHlParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


@register_indicator
class SessionHighLow(_Mixin, Indicator):
    id = "session_hl"
    outputs: ClassVar[list[str]] = [
        "asia_high", "asia_low", "asia_done", "london_high", "london_low", "ny_high", "ny_low",
    ]  # fmt: skip
    reference = "High and low of the Asian (Tokyo until London opens), London and New York sessions of the current session day, windows from config `sessions` with DST handled through zoneinfo"
    asset_classes: ClassVar[set] = {"fx", "crypto", "commodity", "etf_index"}  # type: ignore[type-arg]

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        s = Sess(df, ctx)
        cfg = ctx.sessions
        for need in ("tokyo", "london", "newyork_fx"):
            if need not in cfg:
                raise IndicatorError(f"session_hl needs config sessions.{need}")
        win: dict[str, dict[pd.Timestamp, tuple[pd.Timestamp, pd.Timestamp]]] = {
            n: {} for n in ("asia", "london", "ny")
        }
        for d in s.key.unique():
            dd: date = d.date()
            lo = clock.session_window_utc(cfg["london"], dd)
            ti = clock.session_window_utc(cfg["tokyo"], dd)
            ny = clock.session_window_utc(cfg["newyork_fx"], dd)
            win["asia"][d] = (pd.Timestamp(ti[0]), min(pd.Timestamp(ti[1]), pd.Timestamp(lo[0])))
            win["london"][d] = (pd.Timestamp(lo[0]), pd.Timestamp(lo[1]))
            win["ny"][d] = (pd.Timestamp(ny[0]), pd.Timestamp(ny[1]))
        ts = pd.Series(df.index, index=df.index)
        cols: dict[str, pd.Series] = {}
        for name in ("asia", "london", "ny"):
            a = pd.to_datetime(s.key.map({k: v[0] for k, v in win[name].items()}), utc=True)
            b = pd.to_datetime(s.key.map({k: v[1] for k, v in win[name].items()}), utc=True)
            inside = (ts >= a) & (s.close_ts <= b)
            cols[f"{name}_high"] = s.group(df["high"].where(inside)).cummax().groupby(s.key).ffill()
            cols[f"{name}_low"] = s.group(df["low"].where(inside)).cummin().groupby(s.key).ffill()
            if name == "asia":
                cols["asia_done"] = (s.close_ts >= b).astype(float)
        return _frame(df, cols)


@register_indicator
class TimeContext(_Mixin, Indicator):
    id = "time_context"
    outputs: ClassVar[list[str]] = ["min_since_open", "min_to_close", "dow"]
    reference = "Minutes since the session open and until its close at the end of the bar, and the day of week of the session (Monday = 0)"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        s = Sess(df, ctx)
        to_close = (s.close - s.close_ts).dt.total_seconds() / 60.0
        return _frame(
            df,
            {"min_since_open": s.elapsed_min, "min_to_close": to_close, "dow": s.key.dt.dayofweek},
        )


@register_indicator
class SpreadAtr(_Mixin, Indicator):
    id = "spread_atr"
    outputs: ClassVar[list[str]] = ["ratio"]
    reference = "Spread over ATR(14): the share of a typical bar move the spread eats; the spread comes from instruments.yaml (context)"
    asset_classes: ClassVar[set] = {"fx", "crypto", "commodity"}  # type: ignore[type-arg]

    def warmup(self) -> int:
        return 15

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        spread = ctx.spread if ctx.spread is not None else np.nan
        atr = pd.Series(_math.atr_wilder(df, 14), index=df.index)
        return _frame(df, {"ratio": spread / atr.where(atr > 0)})


@register_indicator
class EmaRibbon(_Mixin, Indicator):
    id = "ema_ribbon"
    outputs: ClassVar[list[str]] = ["e8", "e13", "e21", "e34", "e55", "order"]
    reference = "EMA ribbon 8/13/21/34/55; order is +1 when the EMAs are stacked fast above slow, -1 when stacked the other way, else 0"
    category = "trend"

    def warmup(self) -> int:
        return 55

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        c = df["close"].to_numpy(float)
        e = {n: _math.ema(c, n) for n in (8, 13, 21, 34, 55)}
        up = (e[8] > e[13]) & (e[13] > e[21]) & (e[21] > e[34]) & (e[34] > e[55])
        dn = (e[8] < e[13]) & (e[13] < e[21]) & (e[21] < e[34]) & (e[34] < e[55])
        order = np.where(up, 1.0, np.where(dn, -1.0, 0.0))
        order[np.isnan(e[55])] = np.nan
        return _frame(df, {f"e{n}": v for n, v in e.items()} | {"order": order})


_SECONDS_TF = {60: "1m", 300: "5m", 900: "15m", 1800: "30m", 3600: "1h", 14400: "4h"}


def base_timeframe(df: pd.DataFrame, ctx: IndicatorContext) -> str:
    """Bar size of `df`: from the context, else the most common bar length of the first rows."""
    if ctx.timeframe:
        return ctx.timeframe
    head = df.iloc[:60]
    secs = int(
        round(
            (pd.to_datetime(head["close_ts"], utc=True) - head.index)
            .dt.total_seconds()
            .mode()
            .iloc[0]
        )
    )
    if secs not in _SECONDS_TF:
        raise IndicatorError(
            f"cannot infer the bar size from {secs}s bars; set IndicatorContext.timeframe"
        )
    return _SECONDS_TF[secs]


class HtfTrendParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(20, ge=2)


@register_indicator
class HtfTrend(_Mixin, Indicator):
    id = "htf_trend"
    params_model = HtfTrendParams
    outputs: ClassVar[list[str]] = ["trend"]
    reference = "Daily trend seen from intraday bars: sign of the last completed daily close minus its SMA(n); NaN until n daily bars exist (completed-bar rule, spec 6.2.6)"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        n = int(self.p.n)
        day = resample_bars(df, ctx.calendar or "xnys", "1d", base_tf=base_timeframe(df, ctx))
        if day.empty:
            return _frame(df, {"trend": np.full(len(df), np.nan)})
        al = htf_feature(
            df,
            day,
            lambda h: pd.Series(
                np.sign(h["close"] - h["close"].rolling(n).mean()), index=h.index, name="trend"
            ),
        )
        return _frame(df, {"trend": al["trend"]})


class AdrParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(14, ge=2)


@register_indicator
class Adr(_Mixin, Indicator):
    id = "adr"
    params_model = AdrParams
    outputs: ClassVar[list[str]] = ["adr", "used"]
    reference = "Average daily range of the previous n sessions (high minus low) and the share of it the current session has used so far"

    def warmup(self) -> int:
        return 1

    def compute(self, df: pd.DataFrame, ctx: IndicatorContext) -> pd.DataFrame:
        s = Sess(df, ctx)
        rng = (s.group(df["high"]).max() - s.group(df["low"]).min()).groupby(level=0).first()
        prior = rng.shift(1).rolling(int(self.p.n), min_periods=int(self.p.n)).mean()
        adr = pd.Series(s.key.map(prior).to_numpy(), index=df.index)
        so_far = s.group(df["high"]).cummax() - s.group(df["low"]).cummin()
        return _frame(df, {"adr": adr, "used": so_far / adr.where(adr > 0)})
