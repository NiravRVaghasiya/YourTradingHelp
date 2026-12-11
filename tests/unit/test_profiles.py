"""Profile model and loader (spec 6.9)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from yourtradinghelp.core.config import ConfigError, load_instruments
from yourtradinghelp.profiles.loader import load_profiles
from yourtradinghelp.profiles.model import Profile

ROOT = Path(__file__).resolve().parents[2] / "config"


def base(**kw: object) -> dict[str, object]:
    d: dict[str, object] = {
        "id": "p", "style": "swing", "asset_class": "fx", "timeframe": "4h", "session": "fx_24x5",
        "cost_model": "fx",
    }  # fmt: skip
    return d | kw


def test_default_profiles_load_and_match_the_registry() -> None:
    p = load_profiles(ROOT / "profiles.yaml")
    assert {"swing_equity", "swing_fx", "position_etf"} <= set(p)
    assert p["swing_fx"].timeframe == "4h" and p["swing_fx"].periods_per_year == 260


def test_spec_defaults_for_shorting_and_risk() -> None:
    assert Profile.model_validate(base()).allow_short is True
    assert (
        Profile.model_validate(
            base(asset_class="equity", session="XNYS", timeframe="1d", cost_model="equity")
        ).allow_short
        is False
    )
    day = Profile.model_validate(
        base(
            style="day",
            asset_class="equity",
            session="XNYS",
            timeframe="5m",
            cost_model="equity_intraday",
            eod_flat=True,
        )
    )
    assert day.risk_per_trade == 0.005


@pytest.mark.parametrize(
    "kw",
    [
        {"asset_class": "equity", "session": "XNYS", "timeframe": "4h", "cost_model": "equity"},
        {"htf": ["1h"]},
        {"session": "XNYS"},
        {"cost_model": "nope"},
        {"eod_flat": True, "timeframe": "1d", "cost_model": "fx"},
    ],
)
def test_invalid_profiles_are_refused(kw: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Profile.model_validate(base(**kw))


def test_unknown_or_mismatched_strategy_is_refused(tmp_path: Path) -> None:
    f = tmp_path / "p.yaml"
    f.write_text(
        "profiles:\n  x:\n    style: swing\n    asset_class: fx\n    timeframe: 1d\n    session: fx_24x5\n"
        "    cost_model: fx\n    strategies: [high52]\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="does not trade fx"):
        load_profiles(f)


def test_instruments_carry_market_cost_fields() -> None:
    inst = load_instruments(ROOT / "instruments.yaml")
    assert inst["EURUSD"].swap_long == -0.5 and inst["GOLD"].financing == 0.05
    assert inst["BTC-USD"].taker_bps == 5
