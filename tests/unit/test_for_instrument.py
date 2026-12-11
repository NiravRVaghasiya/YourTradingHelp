"""A symbol of another market run under a stock profile uses its own days per year and costs
(D168): BTC-USD under swing_equity was annualised with 252 days and stock costs."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from tests.helpers import make_bars
from yourtradinghelp.backtest.runner import run_symbol
from yourtradinghelp.core.config import load_config, load_instruments
from yourtradinghelp.data.store import Store
from yourtradinghelp.profiles.loader import load_profiles
from yourtradinghelp.profiles.model import for_instrument
from yourtradinghelp.strategies.registry import get_strategy

ROOT = Path(__file__).resolve().parents[2]


def test_profile_follows_the_symbols_market() -> None:
    prof = load_profiles(ROOT / "config" / "profiles.yaml")
    inst = load_instruments(ROOT / "config" / "instruments.yaml")
    btc = for_instrument(prof["swing_equity"], inst["BTC-USD"])
    assert (btc.periods_per_year, btc.cost_model) == (365, "crypto")
    eur = for_instrument(prof["day_equity"], inst["EURUSD"])
    assert (eur.periods_per_year, eur.cost_model) == (260, "fx_intraday")
    assert for_instrument(prof["swing_equity"], inst["SPY"]) is prof["swing_equity"]
    assert for_instrument(prof["swing_equity"], None) is prof["swing_equity"]


def test_crypto_backtest_under_a_stock_profile_is_annualised_with_365_days(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "config" / "yourtradinghelp.yaml")
    prof = load_profiles(ROOT / "config" / "profiles.yaml")["swing_equity"]
    inst = load_instruments(ROOT / "config" / "instruments.yaml")["BTC-USD"]
    bars = make_bars("BTC-USD", date(2018, 1, 1), date(2023, 12, 31), calendar="crypto")
    with Store.open(tmp_path) as st:
        st.upsert_bars(bars)
        full = run_symbol(
            st, cfg, prof, get_strategy("sma_cross@20_50"), "BTC-USD", instrument=inst,
            persist=False,
        )["full"]  # fmt: skip
    eq = full.output.equity["equity"].to_numpy()
    total, n = eq[-1] / 100_000.0, len(eq)
    assert full.result.metrics["cagr"] == pytest.approx(total ** (365 / n) - 1.0)
