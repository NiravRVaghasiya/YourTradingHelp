"""Shared literal types (spec section 5)."""

from __future__ import annotations

from typing import Literal, get_args

Action = Literal["BUY", "SELL", "HOLD"]
Regime = Literal["TREND_UP", "TREND_DOWN", "RANGE", "HIGH_VOL"]
Family = Literal[
    "trend",
    "meanrev",
    "momentum",
    "volatility",
    "volume",
    "ml",
    "forecast",
    "carry",
    "seasonal",
    "positioning",
    "event",
    "statarb",
    "sentiment",
]
Style = Literal["position", "swing", "day", "scalp"]
AssetClass = Literal["equity", "etf_index", "fx", "crypto", "commodity"]
Timeframe = Literal["1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w", "1M"]
Calendar = Literal["xnys", "fx", "crypto", "cme_globex"]

ACTIONS: tuple[str, ...] = get_args(Action)
TIMEFRAMES: tuple[str, ...] = get_args(Timeframe)
CALENDARS: tuple[str, ...] = get_args(Calendar)

# Annualisation factor P per asset class (spec section 6.5, Metrics).
PERIODS_PER_YEAR: dict[str, int] = {
    "equity": 252,
    "etf_index": 252,
    "commodity": 252,
    "fx": 260,
    "crypto": 365,
}
