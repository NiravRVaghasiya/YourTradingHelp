"""The four market specialists (spec 6.8.3, 6.8.4): routing, template output, grounding, the brief."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import pytest

from tests.ctxhelpers import series
from tests.helpers import make_bars
from tests.unit.test_agents import EN, make_ctx, make_graph
from yourtradinghelp.agents.grounding import check_output
from yourtradinghelp.agents.market import market_slice
from yourtradinghelp.agents.router import route
from yourtradinghelp.agents.schemas import OUTPUT_MODELS, SpecialistOut
from yourtradinghelp.agents.templates import template_output
from yourtradinghelp.features.base import IndicatorContext

MARKETS: dict[str, dict[str, Any]] = {
    "stocks": {
        "asset_class": "equity",
        "values": {
            "rs_sector.mansfield": 0.12, "earnings_effect.days_since": 4.0,
            "earnings_effect.gap_atr": 2.4, "short_interest.days_to_cover": 6.5,
            "insider_buying.buy_count": 3.0,
        },
        "holding_cost": {"spread": 0.01},
        "schedule": [{"event_id": "earnings:NVDA:2024-03-04", "date": "2024-03-04", "trading_days_away": 2}],
        "not_available": [],
    },
    "fx": {
        "asset_class": "fx",
        "values": {"carry.diff": 2.1, "carry.pct": 0.8, "currency_strength.diff": 0.012, "cot.comm_pct": 0.95},
        "holding_cost": {"swap_long": -0.5, "swap_short": 0.2, "spread": 0.0001},
        "schedule": [{"event_id": "cot_release:2024-03-08", "date": "2024-03-08", "trading_days_away": 5}],
        "not_available": ["dollar_index.corr"],
    },
    "crypto": {
        "asset_class": "crypto",
        "values": {"funding.pct90": 0.97, "open_interest.oi_chg": 0.08, "basis.basis_pct": 1.4},
        "holding_cost": {"funding_last": 0.0004, "spread": 1.0},
        "schedule": [{"event_id": "funding:2024-03-01T00", "date": "2024-03-01", "trading_days_away": 0}],
        "not_available": [],
    },
    "commodities": {
        "asset_class": "commodity",
        "values": {"term_structure.roll_yield": -0.18, "cot.comm_pct": 0.05, "eia_inventory.z": 1.8},
        "holding_cost": {"financing": 0.05, "spread": 0.3},
        "schedule": [{"event_id": "cot_release:2024-03-08", "date": "2024-03-08", "trading_days_away": 5}],
        "not_available": [],
    },
}  # fmt: skip
CLASS = {"stocks": "equity", "fx": "fx", "crypto": "crypto", "commodities": "commodity"}


def _slice(agent: str, action: str = "BUY") -> dict[str, Any]:
    ctx = make_ctx(action)
    ctx.market = MARKETS[agent]
    return ctx.slice(agent)


@pytest.mark.parametrize("agent", list(MARKETS))
def test_each_asset_class_routes_to_its_one_specialist(agent: str) -> None:
    p = route(asset_class=CLASS[agent], confidence=0.5, news_count=0, audit=None, first_in_scan=False,
              budget_limited=False, enabled=EN + list(MARKETS))  # fmt: skip
    assert [a for a in p.agents if a in MARKETS] == [agent] and not p.specialist_missing
    assert OUTPUT_MODELS[agent] is SpecialistOut


def test_etf_index_uses_the_stocks_specialist() -> None:
    p = route(asset_class="etf_index", confidence=0.5, news_count=0, audit=None, first_in_scan=False,
              budget_limited=False, enabled=EN + list(MARKETS))  # fmt: skip
    assert "stocks" in p.agents


@pytest.mark.parametrize("agent", list(MARKETS))
@pytest.mark.parametrize("action", ["BUY", "SELL", "HOLD"])
def test_template_is_valid_and_grounded(agent: str, action: str) -> None:
    sl = _slice(agent, action)
    out = template_output(agent, sl)
    SpecialistOut(**out)
    rep = check_output(agent, out, sl)
    assert rep.ok, rep.messages()
    assert len(out["market_view"].split()) <= 60


def test_factors_split_by_the_signal_direction() -> None:
    buy = template_output("fx", _slice("fx", "BUY"))
    sell = template_output("fx", _slice("fx", "SELL"))
    assert any("Rate differential" in t for t in buy["confirming_factors"])
    assert any("Rate differential" in t for t in sell["conflicting_factors"])
    assert template_output("fx", _slice("fx", "HOLD"))["confirming_factors"] == []
    cr = template_output("crypto", _slice("crypto", "BUY"))
    assert any("crowded longs" in t for t in cr["conflicting_factors"])  # funding at 0.97
    st_ = template_output("stocks", _slice("stocks", "BUY"))
    assert any("squeeze" in t for t in st_["confirming_factors"])
    cm = template_output("commodities", _slice("commodities", "BUY"))
    assert any("contango" in t for t in cm["conflicting_factors"])


def test_event_risk_carries_ids_with_dates_and_costs_are_stated() -> None:
    out = template_output("stocks", _slice("stocks"))
    assert out["event_risk"][0]["event_id"] == "earnings:NVDA:2024-03-04"
    assert out["event_risk"][0]["date"] == "2024-03-04"
    assert "Swap per night" in template_output("fx", _slice("fx"))["holding_cost_note"]
    assert "financing" in template_output("commodities", _slice("commodities"))["holding_cost_note"]
    assert "funding" in template_output("crypto", _slice("crypto"))["holding_cost_note"]


def test_an_invented_event_id_or_number_fails_the_guard() -> None:
    sl = _slice("stocks")
    out = template_output("stocks", sl)
    out["event_risk"][0]["event_id"] = "earnings:NVDA:2099-01-01"
    assert not check_output("stocks", out, sl).ok
    out2 = template_output("stocks", sl)
    out2["confirming_factors"].append("Margins are 47.3 percent")
    assert "47.3" in check_output("stocks", out2, sl).bad_numbers


def test_market_slice_reads_the_indicators_and_names_gaps() -> None:
    bars = make_bars("AAPL", date(2021, 1, 4), date(2022, 6, 30), seed=2).set_index(
        "ts", drop=False
    )
    close = bars["close_ts"].iloc[-1]
    nxt = (close + pd.Timedelta(days=3)).strftime("%Y-%m-%dT21:30:00Z")
    ctx = IndicatorContext(
        calendar="xnys", symbol="AAPL",
        context={"EVENT:earnings": series([nxt], [1.0], [str((close - pd.Timedelta(days=30)).date())])},
    )  # fmt: skip
    m, events = market_slice("equity", "AAPL", bars, ctx, {"spread": 0.01}, close.to_pydatetime())
    assert m["holding_cost"] == {"spread": 0.01}
    assert "rs_sector.mansfield" in m["not_available"]  # no benchmark: named, not invented
    assert events and events[0]["event_id"].startswith("earnings:AAPL:")
    assert 0 <= events[0]["trading_days_away"] <= 3
    assert m["schedule"][0]["date"] == events[0]["event_id"].split(":")[-1]
    fx = market_slice(
        "fx", "EURUSD", bars, IndicatorContext(symbol="EURUSD"), None, close.to_pydatetime()
    )[0]
    assert fx["schedule"][0]["event_id"].startswith("cot_release:")
    cr = market_slice(
        "crypto", "BTC-USD", bars, IndicatorContext(symbol="BTC-USD"), None, close.to_pydatetime()
    )[0]
    assert cr["schedule"][0]["event_id"].startswith("funding:")


def test_the_brief_graph_calls_the_specialist_and_the_brief_quotes_its_view() -> None:
    ctx = make_ctx("BUY")
    ctx.market = MARKETS["stocks"]
    ctx.base["events"] = [{"event_id": "earnings:NVDA:2024-03-04", "trading_days_away": 2}]
    plan = route(asset_class="equity", confidence=0.64, news_count=2, audit=ctx.audit, first_in_scan=True,
                 budget_limited=False, enabled=EN + list(MARKETS))  # fmt: skip
    res = make_graph().run(ctx, plan)
    assert "stocks" in res.agents_called and "stocks" not in res.missing_agents
    assert res.trace["stocks"]["event_risk"][0]["event_id"] == "earnings:NVDA:2024-03-04"
    assert res.brief.market_view  # the Brief carries the specialist view
