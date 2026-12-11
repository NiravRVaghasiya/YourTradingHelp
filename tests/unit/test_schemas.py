from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from yourtradinghelp.core.ids import frame_hash, scan_id, stable_hash, utc_iso
from yourtradinghelp.core.schemas import Bar, Signal

T0 = datetime(2024, 1, 2, 14, 30, tzinfo=UTC)


def _bar(**kw: object) -> Bar:
    base: dict[str, object] = dict(
        symbol="SPY",
        ts=T0,
        close_ts=T0 + timedelta(hours=6, minutes=30),
        timeframe="1d",
        open=100.0,
        high=101.0,
        low=99.0,
        close=100.5,
        volume=10.0,
        source="synthetic",
    )
    base.update(kw)
    return Bar(**base)  # type: ignore[arg-type]


def test_bar_ok_and_normalised_to_utc() -> None:
    plus2 = timezone(timedelta(hours=2))
    b = _bar(ts=T0.astimezone(plus2), close_ts=(T0 + timedelta(hours=1)).astimezone(plus2))
    assert b.ts == T0 and b.ts.utcoffset() == timedelta(0)


def test_naive_datetime_rejected() -> None:
    with pytest.raises(ValidationError):
        _bar(ts=datetime(2024, 1, 2, 14, 30))


@pytest.mark.parametrize(
    "kw",
    [
        {"high": 100.0},  # high below close
        {"low": 100.2},  # low above open
        {"open": -1.0, "low": -2.0},
        {"close_ts": T0},  # close_ts must be after ts
        {"volume": -5.0},
    ],
)
def test_bar_invalid(kw: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        _bar(**kw)


def test_signal_confidence_bounds() -> None:
    kw = dict(
        symbol="SPY",
        ts=T0,
        timeframe="1d",
        profile_id="p",
        strategy_key="sma_cross@20_50",
        family="trend",
        action="BUY",
        reason="r",
        evidence={"a": 1.0},
    )
    Signal(confidence=0.5, **kw)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Signal(confidence=1.5, **kw)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Signal(confidence=0.5, **{**kw, "action": "SHORT"})  # type: ignore[arg-type]


def test_ids_are_deterministic_and_utc_only() -> None:
    assert scan_id("swing_equity", T0) == scan_id("swing_equity", T0)
    # the same instant expressed in another zone gives the same id
    assert scan_id("swing_equity", T0) == scan_id(
        "swing_equity", T0.astimezone(timezone(timedelta(hours=-5)))
    )
    assert scan_id("swing_equity", T0) != scan_id("position_etf", T0)
    assert stable_hash("a", 1) == stable_hash("a", 1)
    assert utc_iso(T0) == "2024-01-02T14:30:00Z"
    with pytest.raises(ValueError):
        scan_id("p", datetime(2024, 1, 2))


def test_frame_hash_order_independent() -> None:
    import pandas as pd

    df = pd.DataFrame({"ts": [1, 2, 3], "v": [1.0, 2.0, 3.0]})
    assert frame_hash(df) == frame_hash(df.iloc[::-1])
    df2 = df.copy()
    df2.loc[2, "v"] = 3.5
    assert frame_hash(df) != frame_hash(df2)
