"""Helpers for indicators that read stored context series, events or other symbols (packs J-N).

A context series is a frame with `ts`, `value` and `available_from` (UTC). A value is visible at a
bar only when `available_from <= the bar's close_ts` (spec 6.1, no look-ahead). Series ids are
`KIND:SYMBOL` in the store; the loader (`data/indicator_context.py`) hands an indicator the series
of its own symbol under the bare `KIND` key, and global series (`VIX`, `DTB3`, `RATE:EUR`) under
their own id.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from yourtradinghelp.features.base import IndicatorContext, IndicatorError


def _utc_ns(x: pd.Series | pd.Index) -> pd.Series:
    return pd.Series(pd.to_datetime(x, utc=True)).astype("datetime64[ns, UTC]")


def bar_close(df: pd.DataFrame) -> pd.Series:
    if "close_ts" not in df.columns:
        raise IndicatorError("this indicator reads context series and needs the close_ts column")
    return _utc_ns(df["close_ts"]).reset_index(drop=True)


def get_series(ctx: IndicatorContext, key: str) -> pd.DataFrame | None:
    s = ctx.context.get(key)
    if s is None or s.empty:
        return None
    return s.sort_values("available_from").reset_index(drop=True)


def asof_frame(df: pd.DataFrame, right: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """For each bar the last row of `right` (frame with `available_from` and `cols`) visible at
    the bar's close. Rows before the first visible value are NaN."""
    left = pd.DataFrame({"c": bar_close(df), "_p": np.arange(len(df))}).sort_values("c")
    r = right[["available_from", *cols]].copy()
    r["available_from"] = _utc_ns(r["available_from"]).to_numpy()
    r = r.sort_values("available_from")
    m = pd.merge_asof(left, r, left_on="c", right_on="available_from", direction="backward")
    m = m.sort_values("_p")
    return pd.DataFrame({c: m[c].to_numpy(float) for c in cols}, index=df.index)


def asof_value(df: pd.DataFrame, ctx: IndicatorContext, key: str) -> np.ndarray:
    s = get_series(ctx, key)
    if s is None:
        return np.full(len(df), np.nan)
    return asof_frame(df, s, ["value"])["value"].to_numpy()


def rolling_pct_rank(x: pd.Series, n: int) -> pd.Series:
    """Percentile (0-1) of each value among the last `n` values including itself."""
    return x.rolling(n, min_periods=max(2, n // 4)).apply(
        lambda w: float((w <= w[-1]).mean()), raw=True
    )


def asof_with_pct(df: pd.DataFrame, ctx: IndicatorContext, key: str, n: int) -> pd.DataFrame:
    """`value` and its percentile among the last `n` observations of the series, both as known
    at each bar's close. The percentile is computed on the series, never on the bar grid."""
    s = get_series(ctx, key)
    if s is None:
        nan = np.full(len(df), np.nan)
        return pd.DataFrame({"value": nan, "pct": nan}, index=df.index)
    s = s.assign(pct=rolling_pct_rank(s["value"].astype(float), n))
    return asof_frame(df, s, ["value", "pct"])


def universe_close(
    ctx: IndicatorContext,
    df: pd.DataFrame,
    symbols: list[str] | None = None,
    *,
    field: str = "close",
    include_self: bool = False,
) -> pd.DataFrame:
    """`field` of each universe symbol on the frame's own bar grid (forward-filled over up to 3
    missing bars). Columns are symbols; `include_self` adds the frame itself under its symbol."""
    cols: dict[str, pd.Series] = {}
    items = dict(ctx.universe)
    if include_self:
        items[ctx.symbol or "__self"] = df
    for sym, b in items.items():
        if symbols is not None and sym not in symbols:
            continue
        s = b[field].astype(float)
        s = s[~s.index.duplicated(keep="last")]
        cols[sym] = s.reindex(df.index).ffill(limit=3)
    return pd.DataFrame(cols, index=df.index)
