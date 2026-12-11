"""Completed-bar higher-timeframe alignment (spec 6.2.6, 11.2).

`htf_align(lower, features)` gives every lower-timeframe bar the value of the **last completed**
higher-timeframe bar: the join key is the higher bar's `close_ts`, and a higher bar is visible to a
lower bar only if `htf.close_ts <= lower.close_ts`. On a 15-minute chart at 10:45 the daily RSI is
yesterday's value. `partial_htf_feature` is the explicit opt-in to the unfinished bar: it is a
separate indicator, rebuilt from the lower bars on every bar.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from yourtradinghelp.data.resample import resample_bars


def htf_align(lower: pd.DataFrame, higher: pd.DataFrame, *, prefix: str = "") -> pd.DataFrame:
    """Columns of `higher` (indexed like `higher`, with a `close_ts` column or index values being
    its bars) as seen from each `lower` row. `lower` needs a `close_ts` column.

    `higher` is a frame of features whose index is the higher bar's open `ts` and which carries
    the column `close_ts` (the higher bar's close instant). Rows before the first completed
    higher bar are NaN.
    """
    if "close_ts" not in lower.columns or "close_ts" not in higher.columns:
        raise ValueError("both frames need a close_ts column")
    right = higher.drop(columns=[c for c in ("ts",) if c in higher.columns]).copy()
    right = right.rename(columns={"close_ts": "htf_close_ts"})
    right["htf_close_ts"] = pd.to_datetime(right["htf_close_ts"], utc=True).astype(
        "datetime64[ns, UTC]"
    )
    right = right.sort_values("htf_close_ts")
    left = pd.DataFrame(
        {"close_ts": pd.to_datetime(lower["close_ts"], utc=True).astype("datetime64[ns, UTC]")},
        index=lower.index,
    )
    left["_pos"] = range(len(left))
    left = left.sort_values("close_ts")
    merged = pd.merge_asof(
        left, right, left_on="close_ts", right_on="htf_close_ts", direction="backward"
    ).sort_values("_pos")
    merged.index = lower.index
    out = merged.drop(columns=["close_ts", "_pos"])
    out = out.rename(columns={c: f"{prefix}{c}" for c in out.columns})
    return out


def htf_feature(
    lower: pd.DataFrame,
    higher_bars: pd.DataFrame,
    fn: Callable[[pd.DataFrame], pd.DataFrame | pd.Series],
    *,
    prefix: str = "",
) -> pd.DataFrame:
    """`fn` computed on the higher bars (causal, on completed bars), then aligned to `lower`."""
    feat = fn(higher_bars)
    f = feat.to_frame(feat.name or "value") if isinstance(feat, pd.Series) else feat.copy()
    f["close_ts"] = higher_bars["close_ts"].to_numpy()
    return htf_align(lower, f, prefix=prefix)


def partial_htf_feature(
    lower: pd.DataFrame,
    calendar: str,
    base_tf: str,
    tf: str,
    fn: Callable[[pd.DataFrame], pd.DataFrame | pd.Series],
    *,
    window: int = 60,
    prefix: str = "partial_",
) -> pd.DataFrame:
    """`partial=True`: the feature of the higher bar still forming at each lower bar.

    For every lower bar the completed higher bars plus one partial bar (the lower bars of the
    current higher bucket so far) go through `fn`, and the last row is kept. The cost is one `fn`
    call per lower bar over the last `window` higher bars (shortcut: fine for tests and charts,
    not for sweeps).
    """
    from yourtradinghelp.data.resample import _bucket_table

    tbl = _bucket_table(calendar, pd.DatetimeIndex(lower.index), tf)
    done = resample_bars(lower, calendar, tf, base_tf=base_tf)
    cols = ["open", "high", "low", "close", "volume"]
    rows: list[pd.Series] = []
    for i in range(len(lower)):
        o = tbl["bucket_open"].iloc[i]
        sofar = lower.iloc[: i + 1]
        cur = sofar[tbl["bucket_open"].iloc[: i + 1] == o]
        part = pd.DataFrame(
            {
                "open": [cur["open"].iloc[0]],
                "high": [cur["high"].max()],
                "low": [cur["low"].min()],
                "close": [cur["close"].iloc[-1]],
                "volume": [cur["volume"].sum()],
                "close_ts": [cur["close_ts"].iloc[-1]],
            },
            index=pd.DatetimeIndex([o], name="ts"),
        )
        before = done[done["close_ts"] <= lower["close_ts"].iloc[i]]
        before = before[before.index < o].iloc[-window:]
        frame = pd.concat([before[[*cols, "close_ts"]], part])
        res = fn(frame)
        last = res.iloc[-1]
        rows.append(
            last
            if isinstance(last, pd.Series)
            else pd.Series({getattr(res, "name", None) or "value": last})
        )
    out = pd.DataFrame(rows)
    out.index = lower.index
    out.columns = [f"{prefix}{c}" for c in out.columns]
    return out
