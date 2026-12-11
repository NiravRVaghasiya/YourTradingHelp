"""L6 sizing (spec 6.6) and the alert rule (spec 6.7)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from yourtradinghelp.alerts.rule import alert_reason
from yourtradinghelp.core.config import RiskCfg
from yourtradinghelp.core.schemas import EnsembleSignal, PositionPlan
from yourtradinghelp.risk.sizing import scale_to_gross, size_position

R = RiskCfg()


def test_long_plan_follows_the_formula() -> None:
    p = size_position("BUY", 100.0, 2.0, "TREND_UP", 0.64, R)
    assert p is not None
    assert p.stop == pytest.approx(96.0) and p.target == pytest.approx(106.0)
    # 1% risk over a 4% stop distance = 25% of equity, capped at 20%
    assert p.size_pct_equity == pytest.approx(0.20)
    assert p.risk_pct_equity == pytest.approx(0.20 * 4 / 100)


def test_uncapped_size_risks_exactly_one_percent() -> None:
    p = size_position("BUY", 100.0, 5.0, "RANGE", 0.5, R)  # stop distance 10% -> size 10%
    assert p is not None
    assert p.size_pct_equity == pytest.approx(0.10)
    assert p.risk_pct_equity == pytest.approx(0.01)


def test_high_vol_halves_the_size() -> None:
    a = size_position("BUY", 100.0, 5.0, "RANGE", 0.5, R)
    b = size_position("BUY", 100.0, 5.0, "HIGH_VOL", 0.5, R)
    assert a is not None and b is not None
    assert b.size_pct_equity == pytest.approx(a.size_pct_equity * 0.5)


@pytest.mark.parametrize(
    ("action", "atr", "conf"),
    [("HOLD", 2.0, 0.9), ("BUY", 2.0, 0.29), ("BUY", 0.0, 0.9), ("BUY", float("nan"), 0.9)],
)
def test_no_plan_cases(action: str, atr: float, conf: float) -> None:
    assert size_position(action, 100.0, atr, "RANGE", conf, R) is None


def test_confidence_exactly_at_the_floor_is_sized() -> None:
    assert size_position("BUY", 100.0, 5.0, "RANGE", 0.3, R) is not None


def test_sell_is_sized_only_when_shorting_is_allowed_and_mirrors() -> None:
    assert size_position("SELL", 100.0, 5.0, "RANGE", 0.5, R) is None
    p = size_position("SELL", 100.0, 5.0, "RANGE", 0.5, R, allow_short=True)
    assert p is not None and p.stop == pytest.approx(110.0) and p.target == pytest.approx(85.0)


def test_stop_below_zero_gives_no_plan() -> None:
    assert size_position("BUY", 10.0, 6.0, "RANGE", 0.9, R) is None


def test_profile_risk_override() -> None:
    p = size_position("BUY", 100.0, 5.0, "RANGE", 0.5, R, risk_per_trade=0.005)
    assert p is not None and p.size_pct_equity == pytest.approx(0.05)


def _sig(sym: str, size: float | None) -> EnsembleSignal:
    plan = (
        None
        if size is None
        else PositionPlan(
            entry_ref=100, stop=95, target=110, size_pct_equity=size, risk_pct_equity=size / 10
        )
    )
    return EnsembleSignal(
        symbol=sym, ts=datetime(2024, 1, 2, tzinfo=UTC), timeframe="1d", profile_id="p",
        action="BUY", score=0.5, confidence=0.5, regime="RANGE", votes=[], weights={}, sizing=plan,
    )  # fmt: skip


def test_gross_exposure_is_scaled_pro_rata() -> None:
    sigs = [
        _sig("A", 0.20),
        _sig("B", 0.20),
        _sig("C", 0.20),
        _sig("D", 0.20),
        _sig("E", 0.20),
        _sig("F", 0.20),
        _sig("G", None),
    ]
    f = scale_to_gross(sigs, 1.0)
    assert f == pytest.approx(1.0 / 1.2)
    total = sum(s.sizing.size_pct_equity for s in sigs if s.sizing)
    assert total == pytest.approx(1.0)
    assert sigs[0].sizing is not None and sigs[0].sizing.risk_pct_equity == pytest.approx(
        0.02 / 1.2
    )
    assert sigs[-1].sizing is None


def test_under_the_limit_nothing_changes() -> None:
    sigs = [_sig("A", 0.2), _sig("B", 0.3)]
    assert scale_to_gross(sigs, 1.0) == 1.0
    assert sigs[0].sizing is not None and sigs[0].sizing.size_pct_equity == 0.2


@pytest.mark.parametrize(
    ("prev", "prev_c", "act", "conf", "want"),
    [
        (None, None, "BUY", 0.9, None),  # no history: silent
        ("HOLD", 0.1, "BUY", 0.3, "action_change"),
        ("BUY", 0.59, "BUY", 0.6, "confidence_cross"),
        ("BUY", 0.6, "BUY", 0.8, None),  # already above: no new alert
        ("BUY", 0.7, "BUY", 0.5, None),  # downward cross never alerts
        ("BUY", 0.5, "BUY", 0.59, None),
        ("BUY", 0.5, "SELL", 0.7, "action_change"),
    ],
)
def test_alert_rule(
    prev: str | None, prev_c: float | None, act: str, conf: float, want: str | None
) -> None:
    assert alert_reason(prev, prev_c, act, conf) == want
