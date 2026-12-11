"""Golden backtest: fixed synthetic series + `sma_cross@20_50` -> stored exact metrics (spec 11.3).

Regenerate deliberately with `python -m tests.golden.golden_case` after an intended change.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from tests.helpers import make_bars
from yourtradinghelp.backtest.costs import EquityCosts
from yourtradinghelp.backtest.engine import BacktestParams, run_backtest
from yourtradinghelp.strategies.base import run_strategy
from yourtradinghelp.strategies.registry import get_strategy

GOLDEN = Path(__file__).with_name("sma_cross_20_50.json")


def compute() -> dict[str, dict[str, float]]:
    bars = make_bars("SPY", date(2015, 1, 2), date(2022, 12, 30), seed=7).set_index(
        "ts", drop=False
    )
    s = get_strategy("sma_cross@20_50")
    sig = run_strategy(s, bars)
    out: dict[str, dict[str, float]] = {}
    for name, overlay in (("overlay_on", True), ("overlay_off", False)):
        r = run_backtest(
            bars, sig, EquityCosts(10, 5), BacktestParams(apply_risk_overlay=overlay),
            symbol="SPY", strategy_key=s.key,
        )  # fmt: skip
        m = {**r.metrics, **{f"bh_{k}": v for k, v in r.benchmark_metrics.items()}, **r.comparison}
        m["final_equity"] = float(r.equity["equity"].iloc[-1])
        m["bars"] = float(len(bars))
        out[name] = {
            k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in m.items()
        }  # type: ignore[misc]
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    GOLDEN.write_text(json.dumps(compute(), indent=2, sort_keys=True), encoding="utf-8")
    print("wrote", GOLDEN, pd.__version__)
