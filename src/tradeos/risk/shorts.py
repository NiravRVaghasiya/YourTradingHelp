"""Short-side eligibility (spec 6.6.1). Pure functions, causal.

Stocks and ETFs can be shorted only when the 20-bar average dollar volume at the signal bar's
close is at least `shorts.min_dollar_volume` (default $20M) and the close is above
`shorts.min_price` (default $5), and the symbol is not blocked in `shorts.hard_to_borrow`.
`hard_to_borrow` is either a list (blocked) or a mapping symbol -> annual bps (a higher borrow
rate, or null to block). FX, CFD, futures and crypto are not screened: shorting is native there.
Signals that fail are shown but not sized.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STOCK_CLASSES = frozenset({"equity", "etf_index"})
DV_WINDOW = 20


def is_blocked(shorts: dict[str, Any], symbol: str) -> bool:
    htb = shorts.get("hard_to_borrow") or []
    if isinstance(htb, dict):
        return symbol in htb and htb[symbol] is None
    return symbol in htb


def short_eligible(
    bars: pd.DataFrame, asset_class: str, shorts: dict[str, Any], symbol: str = ""
) -> np.ndarray:
    """One bool per bar: may a NEW short be opened on the decision taken at this bar's close."""
    n = len(bars)
    if asset_class not in STOCK_CLASSES:
        return np.ones(n, dtype=bool)
    if is_blocked(shorts, symbol):
        return np.zeros(n, dtype=bool)
    dv = (bars["close"] * bars["volume"]).rolling(DV_WINDOW, min_periods=DV_WINDOW).mean()
    ok = (dv >= float(shorts.get("min_dollar_volume", 20_000_000))) & (
        bars["close"] > float(shorts.get("min_price", 5.0))
    )
    return ok.fillna(False).to_numpy(dtype=bool)
