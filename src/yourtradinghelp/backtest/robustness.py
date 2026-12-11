"""Parameter robustness (spec 6.5, `robustness.py`).

`yth backtest SYMBOL --strategy KEY --grid fast=10:40:5,slow=30:120:10` sweeps a 2-parameter
grid on the VALIDATION slice only (the caller supplies `evaluate`, which returns the validation
returns of one parameter set). The result is a Sharpe matrix (the heatmap), the smoothness score
(the share of the 8 neighbouring cells whose Sharpe is within one bootstrap standard error of the
chosen cell) and the "lucky spike" flag (smoothness below 0.5). The same matrices of returns feed
PBO (`stats.pbo`), so the trial count of a sweep is the number of cells.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from yourtradinghelp.backtest.stats import bootstrap_ci, sharpe_of

SPIKE_BELOW = 0.5


def parse_grid(text: str) -> dict[str, list[float]]:
    """`fast=10:40:5,slow=30:120:10` -> {"fast": [10, 15, ..., 40], "slow": [30, 40, ..., 120]}."""
    out: dict[str, list[float]] = {}
    for part in text.split(","):
        name, _, rng = part.partition("=")
        name = name.strip()
        bits = rng.split(":")
        if not name or len(bits) != 3:
            raise ValueError(f"bad grid part {part!r}; expected name=start:stop:step")
        lo, hi, step = (float(b) for b in bits)
        if step <= 0 or hi < lo:
            raise ValueError(f"bad grid range in {part!r}")
        n = int(round((hi - lo) / step)) + 1
        vals = [lo + i * step for i in range(n)]
        out[name] = [int(v) if float(v).is_integer() else v for v in vals]
    if len(out) != 2:
        raise ValueError("the grid needs exactly two parameters")
    return out


@dataclass
class GridResult:
    names: tuple[str, str]
    axes: tuple[list[float], list[float]]
    sharpe: np.ndarray  # len(axes[0]) x len(axes[1]); NaN where the cell could not be run
    chosen: tuple[int, int]
    smoothness: float
    spike: bool
    returns: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # T x cells (PBO input)

    @property
    def n_cells(self) -> int:
        return int(self.sharpe.size)

    def to_json(self) -> dict[str, object]:
        sharpe = self.sharpe.astype(object)
        sharpe[np.isnan(self.sharpe)] = None  # JSON has no NaN
        return {
            "names": list(self.names), "axes": [list(a) for a in self.axes],
            "sharpe": sharpe.tolist(),
            "chosen": list(self.chosen), "smoothness": self.smoothness, "spike": self.spike,
        }  # fmt: skip


def smoothness(sharpe: np.ndarray, chosen: tuple[int, int], se: float) -> float:
    """Share of the (up to 8) neighbouring cells within `se` of the chosen cell's Sharpe."""
    i, j = chosen
    base = sharpe[i, j]
    if np.isnan(base):
        return 0.0
    near = 0
    total = 0
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            a, b = i + di, j + dj
            if 0 <= a < sharpe.shape[0] and 0 <= b < sharpe.shape[1]:
                total += 1
                if not np.isnan(sharpe[a, b]) and abs(sharpe[a, b] - base) <= se:
                    near += 1
    return near / total if total else 0.0


def sweep(
    evaluate: Callable[[dict[str, float]], np.ndarray | None],
    grid: dict[str, list[float]],
    chosen: dict[str, float] | None,
    periods: float,
    *,
    seed: int = 0,
) -> GridResult:
    """Run `evaluate` for every cell. `chosen` is the configured parameter set (the best cell
    when it is not on the grid)."""
    (n1, a1), (n2, a2) = list(grid.items())
    sh = np.full((len(a1), len(a2)), np.nan)
    cols: list[np.ndarray] = []
    rets: dict[tuple[int, int], np.ndarray] = {}
    for i, v1 in enumerate(a1):
        for j, v2 in enumerate(a2):
            r = evaluate({n1: v1, n2: v2})
            if r is None or len(r) < 2:
                continue
            sh[i, j] = sharpe_of(r, periods)
            rets[(i, j)] = np.asarray(r, dtype=float)
    if not rets:
        return GridResult((n1, n2), (a1, a2), sh, (0, 0), 0.0, True)
    if chosen and chosen.get(n1) in a1 and chosen.get(n2) in a2:
        ci = (a1.index(chosen[n1]), a2.index(chosen[n2]))
    else:
        bi = np.unravel_index(int(np.nanargmax(sh)), sh.shape)
        ci = (int(bi[0]), int(bi[1]))
    if ci not in rets:
        best = np.unravel_index(int(np.nanargmax(sh)), sh.shape)
        ci = (int(best[0]), int(best[1]))
    se = bootstrap_ci(rets[ci], periods, n_boot=500, seed=seed)["sharpe_se"]
    if not np.isfinite(se):
        se = 1.0 / np.sqrt(max(len(rets[ci]) / periods, 1e-9))
    sm = smoothness(sh, ci, float(se))
    t = min(len(v) for v in rets.values())
    cols = [rets[k][-t:] for k in sorted(rets)]
    return GridResult((n1, n2), (a1, a2), sh, ci, sm, sm < SPIKE_BELOW, np.column_stack(cols))


def grid_backtest(
    store: Any,
    cfg: Any,
    profile: Any,
    strategy_key: str,
    symbol: str,
    grid: dict[str, list[float]],
    *,
    instrument: Any = None,
    persist: bool = True,
) -> GridResult:
    """Sweep `grid` for one strategy on one symbol, on the validation slice only (D12), and
    store the heatmap in `robustness_runs` (its cell count joins the trial count)."""
    from yourtradinghelp.backtest.runner import run_symbol
    from yourtradinghelp.core.ids import canonical_json, stable_hash
    from yourtradinghelp.strategies.registry import get_strategy

    base = get_strategy(strategy_key)
    fields = set(type(base).params_model.model_fields)
    for name in grid:
        if name not in fields:
            raise ValueError(f"{strategy_key} has no parameter {name!r}; it has {sorted(fields)}")
    cls = type(base)

    def evaluate(params: dict[str, float]) -> np.ndarray | None:
        try:
            s = cls(**(base.p.model_dump() | params))
            runs = run_symbol(store, cfg, profile, s, symbol, persist=False, instrument=instrument)
        except (ValueError, RuntimeError):
            return None  # an invalid cell (e.g. fast >= slow) stays empty
        v = runs.get("validation")
        if v is None:
            raise ValueError("the grid needs a walk-forward validation slice (more history)")
        eq = v.output.equity
        s_ = pd.Series(
            eq["equity"].to_numpy(float), index=pd.DatetimeIndex(pd.to_datetime(eq["ts"]))
        )
        return (
            s_.groupby(pd.DatetimeIndex(s_.index).normalize())
            .last()
            .pct_change()
            .dropna()
            .to_numpy()
        )

    from yourtradinghelp.profiles.model import for_instrument

    ppy = for_instrument(profile, instrument).periods_per_year
    res = sweep(evaluate, grid, base.p.model_dump(), ppy)
    if persist:
        rid = stable_hash("grid", profile.id, symbol, strategy_key, canonical_json(grid))
        chosen = {
            "params": {res.names[0]: res.axes[0][res.chosen[0]], res.names[1]: res.axes[1][res.chosen[1]]},
            "cell": list(res.chosen),
        }  # fmt: skip
        store.execute("DELETE FROM robustness_runs WHERE run_id=?", [rid])
        store.execute(
            "INSERT INTO robustness_runs VALUES (?,?,?,?,?,?)",
            [rid, strategy_key, canonical_json({"names": list(res.names), "axes": [list(a) for a in res.axes], "symbol": symbol, "profile": profile.id}),
             canonical_json(res.to_json()["sharpe"]), res.smoothness, canonical_json(chosen)],
        )  # fmt: skip
    return res
