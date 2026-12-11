"""Strategies 21-24, the day strategies (spec 6.3).

All four are long/flat (the short side is Week 8), flat at the close of every session (`eod_flat`),
and read the session through the pack G indicators, so they know nothing about calendars:
a new session starts where `time_context.min_since_open` does not increase. The state is
re-derived inside each session from that session's own bars, so a start offset cannot change it.
The spec's per-strategy stop (other side of the range, range midpoint) is approximated by an exit
signal on the close that crosses that level; the ATR overlay stop of the engine still applies.
"""

from __future__ import annotations

import re
from typing import ClassVar

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from yourtradinghelp.core.enums import Timeframe
from yourtradinghelp.features.base import FeatureSpec, feature
from yourtradinghelp.strategies.base import Strategy, build_output, explain, register

RVOL_MIN = 1.5
BARS_PER_DAY_5M = 78


def session_starts(min_since_open: np.ndarray) -> np.ndarray:
    """Boolean per bar: True on the first bar of a session (the minute counter did not rise)."""
    m = np.asarray(min_since_open, dtype=float)
    first = np.ones(len(m), dtype=bool)
    first[1:] = ~(m[1:] > m[:-1])
    return first


class _DayStrategy(Strategy):
    styles = {"day"}
    eod_flat = True
    timeframe: ClassVar[Timeframe] = "5m"


# ---- 21 ORB ----------------------------------------------------------------------------------


class OrbParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    minutes: int = Field(15, ge=5, le=60)


@register
class Orb(_DayStrategy):
    """A close beyond the opening range with time-of-day relative volume above 1.5 and the daily
    trend agreeing -> BUY (the short side needs Week 8). The position ends when a close falls back
    under the range low (the other side of the range), and the engine flattens at the close."""

    id = "orb"
    family = "volatility"
    params_model = OrbParams
    regime_affinity = {"TREND_UP": 0.9, "TREND_DOWN": 0.4, "RANGE": 0.3, "HIGH_VOL": 0.6}
    asset_classes = {"equity", "etf_index"}

    def warmup(self) -> int:
        return BARS_PER_DAY_5M * 22  # 20 completed daily bars for the daily trend, plus margin

    def required_features(self) -> list[FeatureSpec]:
        return [
            feature("opening_range", alias="or", minutes=self.p.minutes),
            feature("tod_rvol", alias="rv", days=20),
            feature("htf_trend", alias="ht", n=20),
            feature("time_context", alias="tc"),
        ]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        close = df["close"].to_numpy(float)
        orh, orl = df["or.high"].to_numpy(float), df["or.low"].to_numpy(float)
        rvol, trend = df["rv.rvol"].to_numpy(float), df["ht.trend"].to_numpy(float)
        first = session_starts(df["tc.min_since_open"].to_numpy(float))
        state = np.zeros(n)
        conf = np.zeros(n)
        long_on = False
        c = 0.0
        for i in range(n):
            if first[i]:
                long_on, c = False, 0.0
            if not long_on and close[i] > orh[i] and rvol[i] > RVOL_MIN and trend[i] > 0:
                long_on = True
                c = min((close[i] - orh[i]) / max(orh[i] - orl[i], 1e-12), 1.0)
            elif long_on and close[i] < orl[i]:
                long_on = False
            state[i], conf[i] = (1.0 if long_on else 0.0), (c if long_on else 0.0)
        action = np.where(state > 0, "BUY", "SELL")
        words = np.where(state > 0, "Opening-range breakout", "No breakout")
        reasons, ev = explain(
            "{w}: close {close:.2f}, {minutes:.0f}-minute range {orl:.2f} to {orh:.2f}, relative volume {rvol:.2f}",
            {"close": close, "minutes": np.full(n, float(self.p.minutes)), "orl": np.nan_to_num(orl), "orh": np.nan_to_num(orh), "rvol": np.nan_to_num(rvol)},
            words,
        )  # fmt: skip
        return build_output(df.index, action, conf, reasons, ev, self.warmup())


# ---- 22 VWAP reversion -------------------------------------------------------------------------


class VwapParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    band: str = "2sd"

    @field_validator("band")
    @classmethod
    def _band(cls, v: str) -> str:
        if not re.fullmatch(r"\d+(\.\d+)?sd", v):
            raise ValueError("band looks like 2sd")
        return v

    @property
    def sigmas(self) -> float:
        return float(self.band[:-2])


@register
class VwapRevert(_DayStrategy):
    """Price under the lower session-VWAP band with RSI(7) under 20 -> BUY (fade up toward VWAP).
    Target VWAP, time stop after 12 bars, and off on trend days (the initial balance broken by more
    than its own size). Fades of the upper band are shorts, which arrive in Week 8."""

    id = "vwap_revert"
    family = "meanrev"
    params_model = VwapParams
    regime_affinity = {"TREND_UP": 0.3, "TREND_DOWN": 0.3, "RANGE": 0.9, "HIGH_VOL": 0.5}
    asset_classes = {"equity", "etf_index", "fx", "crypto", "commodity"}
    TIME_STOP = 12

    def warmup(self) -> int:
        return 78

    def required_features(self) -> list[FeatureSpec]:
        return [
            feature("session_vwap", alias="vw"),
            feature("rsi", alias="rs", n=7),
            feature("initial_balance", alias="ib"),
            feature("time_context", alias="tc"),
        ]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        k = self.p.sigmas
        close, vwap, z = (df[c].to_numpy(float) for c in ("close", "vw.vwap", "vw.z"))
        rsi, ext = df["rs.rsi"].to_numpy(float), df["ib.ext"].to_numpy(float)
        first = session_starts(df["tc.min_since_open"].to_numpy(float))
        state, conf = np.zeros(n), np.zeros(n)
        held, c0 = 0, 0.0
        for i in range(n):
            if first[i]:
                held, c0 = 0, 0.0
            if held:
                held += 1
                if close[i] >= vwap[i] or held > self.TIME_STOP:
                    held, c0 = 0, 0.0
            trend_day = not np.isnan(ext[i]) and abs(ext[i]) > 1.0
            if not held and not trend_day and not np.isnan(ext[i]) and z[i] <= -k and rsi[i] < 20.0:
                held, c0 = 1, min(abs(z[i]) / 3.0, 1.0)
            state[i], conf[i] = (1.0 if held else 0.0), (c0 if held else 0.0)
        action = np.where(state > 0, "BUY", "SELL")
        words = np.where(state > 0, "Stretched below VWAP", "Not stretched")
        reasons, ev = explain(
            "{w}: close {close:.2f}, VWAP {vwap:.2f}, {z:.2f} sigma from VWAP, short RSI {rsi:.1f}",
            {"close": close, "vwap": np.nan_to_num(vwap), "z": np.nan_to_num(z), "rsi": np.nan_to_num(rsi)},
            words,
        )  # fmt: skip
        return build_output(df.index, action, conf, reasons, ev, self.warmup())


# ---- 23 intraday momentum -----------------------------------------------------------------------


class NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


@register
class IntradayMomentum(_DayStrategy):
    """Sign of the overnight + first-30-minute return -> hold in that direction for the last 30
    minutes (long only here), flat at the close (Gao, Han, Li & Zhou). Confidence is the percentile
    of the absolute signal among earlier sessions."""

    id = "intraday_momentum"
    family = "momentum"
    params_model = NoParams
    regime_affinity = {"TREND_UP": 0.6, "TREND_DOWN": 0.6, "RANGE": 0.5, "HIGH_VOL": 0.5}
    asset_classes = {"etf_index"}

    def warmup(self) -> int:
        return BARS_PER_DAY_5M * 2

    def required_features(self) -> list[FeatureSpec]:
        return [feature("overnight_first30", alias="o30"), feature("time_context", alias="tc")]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        sig = df["o30.signal"].to_numpy(float)
        to_close = df["tc.min_to_close"].to_numpy(float)
        first = session_starts(df["tc.min_since_open"].to_numpy(float))
        past: list[float] = []
        state, conf = np.zeros(n), np.zeros(n)
        today = np.nan
        for i in range(n):
            if first[i]:
                if not np.isnan(today):
                    past.append(abs(today))
                today = np.nan
            if not np.isnan(sig[i]):
                today = sig[i]
            if to_close[i] <= 30.0 and not np.isnan(sig[i]) and sig[i] > 0:
                state[i] = 1.0
                conf[i] = float(np.mean(np.asarray(past) <= abs(sig[i]))) if past else 0.0
        action = np.where(state > 0, "BUY", "SELL")
        words = np.where(state > 0, "Positive overnight and opening momentum", "No momentum trade")
        reasons, ev = explain(
            "{w}: overnight plus opening-half-hour return {s:.4f}, {m:.0f} minutes to the close",
            {"s": np.nan_to_num(sig), "m": np.nan_to_num(to_close)},
            words,
        )  # fmt: skip
        return build_output(df.index, action, conf, reasons, ev, self.warmup())


# ---- 24 session breakout ------------------------------------------------------------------------


@register
class SessionBreakout(_DayStrategy):
    """London breaks the Asian range (Tokyo until London opens), the range is at most 0.5 x ADR
    and less than 60% of ADR is used -> BUY (long only). Ends when a close falls under the range
    midpoint; flat at the New York close."""

    id = "session_breakout"
    family = "volatility"
    params_model = NoParams
    regime_affinity = {"TREND_UP": 0.7, "TREND_DOWN": 0.7, "RANGE": 0.3, "HIGH_VOL": 0.5}
    asset_classes = {"fx", "crypto"}
    timeframe = "15m"

    def warmup(self) -> int:
        return 96 * 15  # 14 sessions of ADR on 15-minute bars, plus margin

    def required_features(self) -> list[FeatureSpec]:
        return [
            feature("session_hl", alias="hl"),
            feature("adr", alias="ad", n=14),
            feature("time_context", alias="tc"),
        ]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        close = df["close"].to_numpy(float)
        ah, al = df["hl.asia_high"].to_numpy(float), df["hl.asia_low"].to_numpy(float)
        done = df["hl.asia_done"].to_numpy(float)
        lh = df["hl.london_high"].to_numpy(float)
        adr, used = df["ad.adr"].to_numpy(float), df["ad.used"].to_numpy(float)
        first = session_starts(df["tc.min_since_open"].to_numpy(float))
        state, conf = np.zeros(n), np.zeros(n)
        on, c = False, 0.0
        for i in range(n):
            if first[i]:
                on, c = False, 0.0
            ok = (
                done[i] == 1.0
                and not np.isnan(lh[i])
                and not np.isnan(adr[i])
                and not np.isnan(ah[i])
            )
            if (
                ok
                and not on
                and close[i] > ah[i]
                and (ah[i] - al[i]) <= 0.5 * adr[i]
                and used[i] < 0.6
            ):
                on, c = True, min((close[i] - ah[i]) / adr[i], 1.0)
            elif on and close[i] < (ah[i] + al[i]) / 2.0:
                on = False
            state[i], conf[i] = (1.0 if on else 0.0), (c if on else 0.0)
        action = np.where(state > 0, "BUY", "SELL")
        words = np.where(state > 0, "London broke the Asian range", "No range break")
        reasons, ev = explain(
            "{w}: close {close:.5f}, Asian range {lo:.5f} to {hi:.5f}, {used:.2f} of the average daily range used",
            {"close": close, "lo": np.nan_to_num(al), "hi": np.nan_to_num(ah), "used": np.nan_to_num(used)},
            words,
        )  # fmt: skip
        return build_output(df.index, action, conf, reasons, ev, self.warmup())
