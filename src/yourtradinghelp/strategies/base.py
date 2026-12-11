"""Strategy ABC and registration (spec 6.3).

`generate(df)` is vectorised over bars + features and returns, per row, `action`,
`confidence`, `reason` and `evidence`. Row t may only use rows <= t. `action` is a target
state on every bar after warmup (BUY = long, SELL = flat, or short when allowed); HOLD means
no opinion and votes 0 (spec 6.3, D9).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, TypeVar

import numpy as np
import pandas as pd
from pydantic import BaseModel

from yourtradinghelp.core.enums import ACTIONS, AssetClass, Family, Regime, Style, Timeframe
from yourtradinghelp.core.schemas import Signal
from yourtradinghelp.features.base import FeatureSpec, IndicatorContext
from yourtradinghelp.features.pipeline import FeatureStore

OUTPUT_COLUMNS = ["action", "confidence", "reason", "evidence"]
WARMUP_REASON = "warming up"


class StrategyError(RuntimeError):
    """A strategy broke its contract or was misconfigured."""


class Strategy(ABC):
    id: ClassVar[str]
    family: ClassVar[Family]
    params_model: ClassVar[type[BaseModel]]
    regime_affinity: ClassVar[dict[Regime, float]]
    styles: ClassVar[set[Style]]
    asset_classes: ClassVar[set[AssetClass]]
    timeframe: ClassVar[Timeframe] = "1d"
    eod_flat: ClassVar[bool] = False
    # Strategies that hold by rule (monthly rebalance, time stop) turn the ATR target off (D1).
    holds_by_rule: ClassVar[bool] = False
    # Reads stored context, the benchmark or the universe (spec 6.2.7 market packs): the generic
    # look-ahead harness runs on bare bars, so these strategies have their own context tests.
    needs_context: ClassVar[bool] = False
    # Tri-state output (spec 6.4: s in {-1, 0, +1}): BUY long, SELL short, HOLD flat. Other
    # strategies are long/flat: their SELL is an exit and HOLD means "no opinion" (engine, 6.5).
    short_capable: ClassVar[bool] = False
    # Bars between the end of training and the first test bar (label horizon + fill), spec 6.3.1.
    purge: ClassVar[int] = 0

    def __init__(self, **params: Any) -> None:
        self.p: Any = self.params_model(**params)

    @property
    def key(self) -> str:
        vals = "_".join(_fmt(v) for v in self.p.model_dump().values())
        return f"{self.id}@{vals}" if vals else self.id

    @abstractmethod
    def warmup(self) -> int:
        """Bars needed before the first valid signal (state strategies include forgetting)."""

    @abstractmethod
    def required_features(self) -> list[FeatureSpec]: ...

    @abstractmethod
    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorised. Input: bars + features indexed by ts. Row t may only use rows <= t."""

    def fit(self, df: pd.DataFrame) -> None:  # ML strategies override
        return None

    def is_trainable(self) -> bool:
        return False


def _fmt(v: Any) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def build_output(
    index: pd.Index,
    action: np.ndarray,
    confidence: np.ndarray,
    reason: list[str],
    evidence: list[dict[str, float]],
    warmup: int,
) -> pd.DataFrame:
    """Assemble the output frame; rows before `warmup - 1` become HOLD / 0 / 'warming up'."""
    act = np.asarray(action, dtype=object).copy()
    conf = np.nan_to_num(np.clip(np.asarray(confidence, dtype=float), 0.0, 1.0), nan=0.0)
    reason = list(reason)
    evidence = list(evidence)
    cut = min(max(warmup - 1, 0), len(index))
    act[:cut] = "HOLD"
    conf[:cut] = 0.0
    for i in range(cut):
        reason[i], evidence[i] = WARMUP_REASON, {}
    return pd.DataFrame(
        {"action": act, "confidence": conf, "reason": reason, "evidence": evidence}, index=index
    )


def state_from_events(
    event: pd.Series, initial: float = -1.0, max_age: int | None = None
) -> pd.Series:
    """Persist the last non-zero event (+1 BUY, -1 SELL); before any event use `initial`.

    `max_age` expires a state `max_age` bars after its event (back to `initial`), so a rare
    event cannot pin the state to a start offset (spec 6.3: state must forget its start).
    """
    state = event.replace(0.0, np.nan).ffill().fillna(initial)
    if max_age is not None:
        pos = pd.Series(
            np.where(event.to_numpy() != 0, np.arange(len(event)), np.nan), index=event.index
        )
        age = np.arange(len(event)) - pos.ffill().to_numpy()
        state = state.where(~(age > max_age), initial)
    return state


def latch(event: pd.Series, value: pd.Series, max_age: int | None = None) -> pd.Series:
    """Carry `value` from the bar of the last event forward (same expiry rule as the state)."""
    v = value.where(event != 0).ffill()
    if max_age is not None:
        pos = pd.Series(
            np.where(event.to_numpy() != 0, np.arange(len(event)), np.nan), index=event.index
        )
        age = np.arange(len(event)) - pos.ffill().to_numpy()
        v = v.where(~(age > max_age), 0.0)
    return v.fillna(0.0)


def explain(
    template: str, cols: dict[str, np.ndarray], words: np.ndarray | None = None
) -> tuple[list[str], list[dict[str, float]]]:
    """Per-bar reason text and evidence. Every number printed is one of `cols` (spec: numbers in
    `reason` also appear in `evidence`), so templates must hold no other digits."""
    n = len(next(iter(cols.values())))
    reasons, evidence = [], []
    for i in range(n):
        row = {k: float(v[i]) for k, v in cols.items()}
        reasons.append(template.format(w=words[i] if words is not None else "", **row))
        evidence.append(row)
    return reasons, evidence


def check_output(strategy: Strategy, df: pd.DataFrame, out: pd.DataFrame) -> None:
    """Contract check used by run_strategy and tests."""
    if list(out.columns) != OUTPUT_COLUMNS or not out.index.equals(df.index):
        raise StrategyError(f"{strategy.key}: bad output shape {list(out.columns)}")
    if not out["action"].isin(ACTIONS).all():
        raise StrategyError(f"{strategy.key}: action outside {ACTIONS}")
    c = out["confidence"]
    if not ((c >= 0) & (c <= 1)).all():
        raise StrategyError(f"{strategy.key}: confidence outside [0, 1]")


def run_strategy(
    strategy: Strategy, bars: pd.DataFrame, ctx: IndicatorContext | None = None
) -> pd.DataFrame:
    """Compute the required features once, then generate and validate the signals."""
    frame = FeatureStore(bars, ctx).frame(strategy.required_features())
    out = strategy.generate(frame)
    check_output(strategy, frame, out)
    return out


def to_signals(
    out: pd.DataFrame,
    strategy: Strategy,
    *,
    symbol: str,
    profile_id: str,
    close_ts: pd.Series | None = None,
    last_only: bool = False,
) -> list[Signal]:
    """Signal models from an output frame. `Signal.ts` is the decision bar's close instant:
    pass the bars' `close_ts` column; without it the output index (bar open) is used."""
    stamps = list(close_ts) if close_ts is not None else list(out.index)
    rows = out.iloc[-1:] if last_only else out
    stamps = stamps[-1:] if last_only else stamps
    return [
        Signal(
            symbol=symbol,
            ts=stamp.to_pydatetime(),
            timeframe=strategy.timeframe,
            profile_id=profile_id,
            strategy_key=strategy.key,
            family=strategy.family,
            action=r.action,
            confidence=float(r.confidence),
            reason=r.reason,
            evidence=dict(r.evidence),
        )
        for stamp, (_, r) in zip(stamps, rows.iterrows(), strict=True)
    ]


_REGISTRY: dict[str, type[Strategy]] = {}
T = TypeVar("T", bound=type[Strategy])


def register(cls: T) -> T:
    for attr in ("id", "family", "params_model", "regime_affinity", "styles", "asset_classes"):
        if not hasattr(cls, attr):
            raise StrategyError(f"{cls.__name__} lacks required attribute {attr!r}")
    if cls.id in _REGISTRY and _REGISTRY[cls.id] is not cls:
        raise StrategyError(f"duplicate strategy id {cls.id!r}")
    _REGISTRY[cls.id] = cls
    return cls


def registry() -> dict[str, type[Strategy]]:
    return _REGISTRY
