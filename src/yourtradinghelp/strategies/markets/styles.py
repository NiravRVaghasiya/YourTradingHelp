"""Strategies 25, 29, 30, 31 and 33 (spec 6.3): market-specific swing strategies.

25, 31 and 33 are short-capable (day 36): BUY long, SELL short, HOLD flat (a run without
shorting reads SELL and HOLD as flat). 29 and 30 stay long/flat. Each
reads stored context that the runner and the scan pass in (`needs_context`): rates, earnings
dates, funding and open interest, COT. With that context missing they stay flat and say why,
never guess. Stops are the engine's ATR stop except where the spec names its own (29).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.core.enums import Style
from yourtradinghelp.features.base import FeatureSpec, feature
from yourtradinghelp.strategies.base import (
    WARMUP_REASON,
    Strategy,
    build_output,
    explain,
    latch,
    register,
    state_from_events,
)

ALL_STYLES: set[Style] = {"position", "swing"}


def _num(x: pd.Series | np.ndarray) -> np.ndarray:
    out: np.ndarray = np.nan_to_num(np.asarray(x, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    return out


def _out(
    df: pd.DataFrame, state: np.ndarray, conf: np.ndarray, template: str, cols: dict, warmup: int,  # type: ignore[type-arg]
    long_word: str, flat_word: str,
) -> pd.DataFrame:  # fmt: skip
    action = np.where(state > 0, "BUY", "SELL")
    words = np.where(state > 0, long_word, flat_word)
    reasons, ev = explain(template, {k: _num(v) for k, v in cols.items()}, words)
    return build_output(df.index, action, _num(conf), reasons, ev, warmup)


def _out3(
    df: pd.DataFrame, state: np.ndarray, conf: np.ndarray, template: str, cols: dict, warmup: int,  # type: ignore[type-arg]
    long_word: str, short_word: str, flat_word: str,
) -> pd.DataFrame:  # fmt: skip
    """Tri-state output: +1 BUY, -1 SELL (short when shorting is on), 0 HOLD (flat)."""
    action = np.where(state > 0, "BUY", np.where(state < 0, "SELL", "HOLD"))
    words = np.where(state > 0, long_word, np.where(state < 0, short_word, flat_word))
    reasons, ev = explain(template, {k: _num(v) for k, v in cols.items()}, words)
    return build_output(df.index, action, _num(conf), reasons, ev, warmup)


class CarryParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fast: int = Field(16, ge=2)
    slow: int = Field(64, ge=3)
    min_diff: float = Field(0.5, ge=0)


@register
class FxCarryTrend(Strategy):
    """Rate differential above `min_diff` percentage points and the trend (EMA fast above slow)
    agreeing -> BUY; exit when the trend turns or the differential falls below the threshold.
    Swaps are in the cost model. The mirror (short the pair) is the short side, Week 8."""

    id = "fx_carry_trend"
    family = "carry"
    params_model = CarryParams
    regime_affinity = {"TREND_UP": 1.0, "TREND_DOWN": 0.6, "RANGE": 0.4, "HIGH_VOL": 0.3}
    styles = ALL_STYLES
    asset_classes = {"fx"}
    needs_context = True
    short_capable = True

    def warmup(self) -> int:
        return int(self.p.slow) + 2

    def required_features(self) -> list[FeatureSpec]:
        return [
            feature("carry", alias="cy"),
            feature("ema", alias="f", n=int(self.p.fast)),
            feature("ema", alias="s", n=int(self.p.slow)),
        ]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        diff, pct = df["cy.diff"], df["cy.pct"]
        gap = (df["f.ema"] - df["s.ema"]) / df["close"]
        long_ok = (diff > self.p.min_diff) & (gap > 0)
        short_ok = (diff < -self.p.min_diff) & (gap < 0)
        state = np.where(long_ok, 1.0, np.where(short_ok, -1.0, 0.0))
        strength = pct.fillna(0.0).where(long_ok, 1.0 - pct.fillna(1.0))
        conf = (strength * np.minimum(1.0, gap.abs() / 0.01)).to_numpy()
        return _out3(
            df, state, conf,
            "{w}: rate differential {diff:.2f} points at percentile {pct:.2f}, trend gap {gap:.4f}",
            {"diff": diff, "pct": pct, "gap": gap}, self.warmup(), "Carry and trend agree",
            "Negative carry and trend agree, short", "No carry edge",
        )  # fmt: skip


class VcpParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


@register
class VcpPocketPivot(Strategy):
    """At least two shrinking pullbacks (a volatility contraction pattern), then a close above
    the pivot on a pocket-pivot volume day -> BUY. Stop: a close below the last contraction low
    (the exit signal), or 60 bars. The relative-strength leg of the original is not required."""

    id = "vcp_pocket_pivot"
    family = "volatility"
    params_model = VcpParams
    regime_affinity = {"TREND_UP": 1.0, "TREND_DOWN": 0.1, "RANGE": 0.3, "HIGH_VOL": 0.4}
    styles = {"swing"}
    asset_classes = {"equity"}
    holds_by_rule = False
    MAX_AGE = 60

    def warmup(self) -> int:
        return 80

    def required_features(self) -> list[FeatureSpec]:
        return [feature("vcp", alias="v", n=3), feature("pocket_pivot", alias="pp")]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        c = df["close"]
        buy = (df["v.contractions"] >= 1) & (c > df["v.pivot"]) & (df["pp.pivot"] > 0)
        ev0 = pd.Series(np.where(buy, 1.0, 0.0), index=df.index)
        stop = latch(ev0, df["v.last_low"], self.MAX_AGE)
        exit_ = (c < stop) & (stop > 0)
        event = pd.Series(np.where(buy, 1.0, np.where(exit_, -1.0, 0.0)), index=df.index)
        state = state_from_events(event, max_age=self.MAX_AGE).to_numpy()
        vol_ratio = df["volume"] / df["volume"].rolling(10).mean()
        conf = (
            df["v.tightness"].fillna(0.0) * np.minimum(1.0, vol_ratio.fillna(0.0) / 2.0)
        ).to_numpy()
        return _out(
            df, state, conf,
            "{w}: {n:.0f} shrinking pullbacks, close {c:.2f} over pivot {p:.2f}, stop below {s:.2f}",
            {"n": df["v.contractions"], "c": c, "p": df["v.pivot"], "s": stop}, self.warmup(),
            "Breakout from a contraction pattern", "No contraction breakout",
        )  # fmt: skip


class PeadParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hold: int = Field(20, ge=1)


@register
class Pead(Strategy):
    """Earnings-day gap above 1.5 ATR on relative volume above 2 -> enter in the gap's direction
    the next day and hold `hold` bars (post-earnings drift). Gap-down is flat here (short side:
    Week 8). Needs the stored EDGAR earnings dates."""

    id = "pead"
    family = "event"
    params_model = PeadParams
    regime_affinity = {"TREND_UP": 0.8, "TREND_DOWN": 0.5, "RANGE": 0.5, "HIGH_VOL": 0.5}
    styles = {"swing"}
    asset_classes = {"equity"}
    holds_by_rule = True
    needs_context = True

    def warmup(self) -> int:
        return 30

    def required_features(self) -> list[FeatureSpec]:
        return [feature("earnings_effect", alias="e")]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        gap, rv, since = df["e.gap_atr"], df["e.rvol"], df["e.days_since"]
        hit = (since == 0) & (gap.abs() > 1.5) & (rv > 2.0)
        event = pd.Series(np.where(hit, np.where(gap > 0, 1.0, -1.0), 0.0), index=df.index)
        state = state_from_events(event, max_age=int(self.p.hold) - 1).to_numpy()
        g = latch(event, gap).to_numpy()
        conf = np.minimum(1.0, np.abs(g) / 3.0)
        r = latch(event, rv).to_numpy()
        out = _out(
            df, state, conf,
            "{w}: earnings gap {g:.2f} ATR on volume {r:.2f} times normal, held for the drift",
            {"g": g, "r": r}, self.warmup(), "Post-earnings drift long", "No qualifying earnings gap",
        )  # fmt: skip
        # no earnings date known yet (none stored, or before the first): no opinion, not "flat" (D168)
        blind = since.isna().to_numpy() & (out["reason"] != WARMUP_REASON).to_numpy()
        out.loc[blind, "action"] = "HOLD"
        out.loc[blind, "confidence"] = 0.0
        out.loc[blind, "reason"] = (
            "No earnings dates stored: import them with yth import-context earnings"
        )
        return out


@register
class FundingContrarian(Strategy):
    """Funding in the top 5% of its 90 days, open interest rising and the close above the upper
    Bollinger band -> crowded longs (flat here, SELL when shorting exists); funding in the bottom
    5% with open interest rising and the close under the lower band -> BUY. Held 7 days."""

    id = "funding_contrarian"
    family = "positioning"
    params_model = VcpParams
    regime_affinity = {"TREND_UP": 0.4, "TREND_DOWN": 0.4, "RANGE": 1.0, "HIGH_VOL": 0.6}
    styles = {"swing"}
    asset_classes = {"crypto"}
    needs_context = True
    short_capable = True
    MAX_AGE = 42  # seven days of 4h bars

    def warmup(self) -> int:
        return 40

    def required_features(self) -> list[FeatureSpec]:
        return [
            feature("funding", alias="fu"),
            feature("open_interest", alias="oi"),
            feature("bbands", alias="bb", n=20, k=2.0),
        ]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        pct, chg, c = df["fu.pct90"], df["oi.oi_chg"], df["close"]
        sell = (pct >= 0.95) & (chg > 0) & (c > df["bb.upper"])
        buy = (pct <= 0.05) & (chg > 0) & (c < df["bb.lower"])
        event = pd.Series(np.where(buy, 1.0, np.where(sell, -1.0, 0.0)), index=df.index)
        state = state_from_events(event, initial=0.0, max_age=self.MAX_AGE).to_numpy()
        p = latch(event, pct).to_numpy()
        conf = np.abs(p - 0.5) * 2.0
        return _out3(
            df, state, conf,
            "{w}: funding percentile {p:.2f}, open interest change {chg:.3f}, close {c:.2f}",
            {"p": pct, "chg": chg, "c": c}, self.warmup(), "Funding extreme short, fade it",
            "Funding extreme long, crowded", "No funding extreme",
        )  # fmt: skip


class CotParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fast: int = Field(16, ge=2)
    slow: int = Field(64, ge=3)


@register
class CotExtreme(Strategy):
    """Commercials' net position in the top 10% of three years and the daily trend turning up
    (EMA fast crossing above slow) -> BUY; the mirror (bottom 10%, trend turning down) -> SELL.
    Weekly data counts from the trading day after its release. Held up to 60 bars."""

    id = "cot_extreme"
    family = "positioning"
    params_model = CotParams
    regime_affinity = {"TREND_UP": 0.6, "TREND_DOWN": 0.6, "RANGE": 0.8, "HIGH_VOL": 0.4}
    styles = {"swing"}
    asset_classes = {"fx", "commodity"}
    needs_context = True
    short_capable = True
    MAX_AGE = 60

    def warmup(self) -> int:
        return int(self.p.slow) + 2

    def required_features(self) -> list[FeatureSpec]:
        return [
            feature("cot", alias="c"),
            feature("ema", alias="f", n=int(self.p.fast)),
            feature("ema", alias="s", n=int(self.p.slow)),
        ]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        pct = df["c.comm_pct"]
        up = df["f.ema"] > df["s.ema"]
        turn_up = up & ~up.shift(1, fill_value=False)
        turn_dn = ~up & up.shift(1, fill_value=False)
        event = pd.Series(
            np.where((pct >= 0.9) & turn_up, 1.0, np.where((pct <= 0.1) & turn_dn, -1.0, 0.0)),
            index=df.index,
        )
        state = state_from_events(event, initial=0.0, max_age=self.MAX_AGE).to_numpy()
        p = latch(event, pct).to_numpy()
        conf = np.clip((np.abs(p - 0.5) - 0.4) / 0.1, 0.0, 1.0)
        return _out3(
            df, state, conf,
            "{w}: commercials' net position at percentile {p:.2f} of three years, net {n:.0f}",
            {"p": pct, "n": df["c.comm_net"]}, self.warmup(), "Commercials at an extreme long",
            "Commercials at an extreme short", "No positioning extreme",
        )  # fmt: skip
