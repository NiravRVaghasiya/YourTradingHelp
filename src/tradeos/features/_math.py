"""Causal smoothing helpers shared by indicators (loops are sequential on purpose)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _first_valid(x: np.ndarray) -> int:
    ok = np.flatnonzero(~np.isnan(x))
    return int(ok[0]) if len(ok) else len(x)


def wilder(x: np.ndarray, n: int) -> np.ndarray:
    """Wilder smoothing seeded with the mean of the first n valid values.

    out[f+n-1] = mean(x[f:f+n]); out[i] = (out[i-1]*(n-1) + x[i]) / n. NaN before that.
    """
    out = np.full(len(x), np.nan)
    f = _first_valid(x)
    s = f + n - 1
    if s >= len(x):
        return out
    out[s] = x[f : s + 1].mean()
    for i in range(s + 1, len(x)):
        out[i] = (out[i - 1] * (n - 1) + x[i]) / n
    return out


def ema(x: np.ndarray, n: int) -> np.ndarray:
    """EMA with alpha 2/(n+1), seeded with the SMA of the first n valid values."""
    out = np.full(len(x), np.nan)
    f = _first_valid(x)
    s = f + n - 1
    if s >= len(x):
        return out
    a = 2.0 / (n + 1)
    out[s] = x[f : s + 1].mean()
    for i in range(s + 1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """TR[i] = max(h-l, |h-c[i-1]|, |l-c[i-1]|); undefined (NaN) on the first bar."""
    tr = np.full(len(close), np.nan)
    if len(close) > 1:
        pc = close[:-1]
        tr[1:] = np.maximum(
            high[1:] - low[1:], np.maximum(np.abs(high[1:] - pc), np.abs(low[1:] - pc))
        )
    return tr


def atr_wilder(df: pd.DataFrame, n: int) -> np.ndarray:
    return wilder(
        true_range(df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()), n
    )


def safe_div(a: pd.Series, b: pd.Series, default: float) -> pd.Series:
    """a / b with `default` where b == 0 (NaN inputs stay NaN)."""
    out = a / b.where(b != 0)
    return out.where(b != 0, default).where(a.notna() & b.notna())
