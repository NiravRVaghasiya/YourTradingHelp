"""Strategies 26, 27, 28 and 32 (spec 6.3): position strategies. Long or flat (SELL = cash)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.features.base import FeatureSpec, feature
from yourtradinghelp.strategies.base import (
    Strategy,
    build_output,
    explain,
    latch,
    register,
    state_from_events,
)
from yourtradinghelp.strategies.markets.styles import _num, _out

ALL_CLASSES = {"equity", "etf_index", "crypto", "commodity", "fx"}


class NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _monthly(
    df: pd.DataFrame, decision: pd.Series, default: float = -1.0
) -> tuple[pd.Series, pd.Series]:
    """Decide on the first bar of each calendar month (from the values known at that bar) and
    hold the decision for the month."""
    month = pd.Series(pd.DatetimeIndex(df.index).month, index=df.index)
    rebalance = (month != month.shift(1)) & month.shift(1).notna()
    return decision.where(rebalance).ffill().fillna(default), rebalance


@register
class Faber10m(Strategy):
    """Previous month-end close above the 10-month SMA of completed monthly closes -> BUY, else
    SELL to cash, decided on the first bar of each month and held (monthly rebalance)."""

    id = "faber_10m"
    family = "trend"
    params_model = NoParams
    regime_affinity = {"TREND_UP": 1.0, "TREND_DOWN": 0.8, "RANGE": 0.3, "HIGH_VOL": 0.5}
    styles = {"position", "swing"}
    asset_classes = {"etf_index", "commodity", "equity"}
    holds_by_rule = True

    def warmup(self) -> int:
        return 10 * 23 + 31

    def required_features(self) -> list[FeatureSpec]:
        return [feature("htf_sma", alias="m", tf="1M", n=10)]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        # the last bar of the previous month closed that month: its flag is the month-end test
        above = df["m.above"].shift(1)
        dist = (df["close"].shift(1) / df["m.sma"].shift(1) - 1.0) * 100.0
        sig, reb = _monthly(df, pd.Series(np.where(above > 0, 1.0, -1.0), index=df.index))
        d = latch(reb.astype(float), dist).to_numpy()
        conf = np.minimum(1.0, np.abs(d) / 10.0)
        return _out(
            df, sig.to_numpy(), conf,
            "Monthly rebalance, {w}: month-end close {d:+.2f} percent from the ten-month average",
            {"d": d}, self.warmup(), "above the average, long", "below the average, cash",
        )  # fmt: skip


class DualParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    months: int = Field(12, ge=1)
    top: float = Field(0.2, gt=0, le=1)


@register
class DualMomentumStrategy(Strategy):
    """12-month return above the T-bill return (FRED DTB3) and in the top 20% of the watchlist
    -> BUY, else SELL, monthly. Alone in its watchlist only the absolute leg applies."""

    id = "dual_momentum"
    family = "momentum"
    params_model = DualParams
    regime_affinity = {"TREND_UP": 1.0, "TREND_DOWN": 0.7, "RANGE": 0.3, "HIGH_VOL": 0.5}
    styles = {"position"}
    asset_classes = {"equity", "etf_index"}
    holds_by_rule = True
    needs_context = True

    def warmup(self) -> int:
        return int(self.p.months) * 21 + 31

    def required_features(self) -> list[FeatureSpec]:
        return [feature("dual_momentum", alias="d", months=int(self.p.months))]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        ret, rf, rank, peers = (df[f"d.{k}"] for k in ("ret", "rf", "rank", "peers"))
        absolute = ret > rf
        relative = (rank >= 1.0 - float(self.p.top) - 1e-12) | (peers < 1)
        sig, reb = _monthly(df, pd.Series(np.where(absolute & relative, 1.0, -1.0), index=df.index))
        r = latch(reb.astype(float), ret * 100.0).to_numpy()
        k = latch(reb.astype(float), rank.fillna(1.0)).to_numpy()
        conf = np.clip(k, 0.0, 1.0)
        return _out(
            df, sig.to_numpy(), conf,
            "Monthly rebalance, {w}: return {r:+.2f} percent, relative rank {k:.2f}",
            {"r": r, "k": k}, self.warmup(), "momentum beats cash and peers, long", "not top-ranked or below cash, out",
        )  # fmt: skip


@register
class WeinsteinStage2(Strategy):
    """Weekly close crosses above a rising 30-week SMA with Mansfield RS above 0 and weekly volume
    at least twice its 10-week average -> BUY; stage 4 (below a falling 30-week SMA) -> SELL.
    Needs the benchmark for Mansfield RS: without one it never buys."""

    id = "weinstein_stage2"
    family = "trend"
    params_model = NoParams
    regime_affinity = {"TREND_UP": 1.0, "TREND_DOWN": 0.2, "RANGE": 0.3, "HIGH_VOL": 0.4}
    styles = {"position"}
    asset_classes = {"equity", "etf_index"}
    needs_context = True

    def warmup(self) -> int:
        return 30 * 5 + 5 * 5 + 270

    def required_features(self) -> list[FeatureSpec]:
        return [
            feature("weinstein_entry", alias="w"),
            feature("weinstein_stage", alias="st"),
            feature("rs_sector", alias="rs"),
        ]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        week = df["w.week"]
        new_week = week != week.shift(1)
        mans = df["rs.mansfield"]
        buy = new_week & (df["w.breakout"] > 0) & (mans > 0)
        sell = new_week & (df["w.stage4"] > 0)
        event = pd.Series(np.where(buy, 1.0, np.where(sell, -1.0, 0.0)), index=df.index)
        state = state_from_events(event, max_age=26 * 5).to_numpy()  # half a year of daily bars
        m = latch(event, mans).to_numpy()
        conf = np.clip(np.abs(m) * 5.0, 0.0, 1.0)
        return _out(
            df, state, conf,
            "{w}: Mansfield relative strength {m:.3f} at the weekly breakout",
            {"m": m}, self.warmup(), "Stage two breakout", "Not in stage two",
        )  # fmt: skip


@register
class TurnOfMonth(Strategy):
    """Long from the last trading day of the month to the third trading day of the next, flat
    otherwise. Fixed confidence 0.5: calendar effects are weak."""

    id = "turn_of_month"
    family = "seasonal"
    params_model = NoParams
    regime_affinity = {"TREND_UP": 0.6, "TREND_DOWN": 0.4, "RANGE": 0.6, "HIGH_VOL": 0.4}
    styles = {"position"}
    asset_classes = {"equity", "etf_index"}
    holds_by_rule = True

    def warmup(self) -> int:
        return 5

    def required_features(self) -> list[FeatureSpec]:
        return [feature("seasonality", alias="se")]

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        flag = df["se.turn_of_month"].fillna(0.0).to_numpy()
        reasons, ev = explain(
            "{w}: turn-of-month flag {f:.0f}",
            {"f": flag},
            np.where(flag > 0, "In the window", "Outside the window"),
        )
        return build_output(
            df.index,
            np.where(flag > 0, "BUY", "SELL"),
            np.full(len(df), 0.5),
            reasons,
            ev,
            self.warmup(),
        )


__all__ = ["_num"]
