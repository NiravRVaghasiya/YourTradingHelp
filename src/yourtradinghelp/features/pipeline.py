"""FeatureStore: compute each (indicator, params) once per run (spec 6.2.1).

The cache lives on the instance, which is bound to one bars frame, so it can never serve a
stale series after bars change. Strategies list `required_features()`; only those are computed.
Repainting indicators (`causal=False`) are refused here: they are display-only.
"""

from __future__ import annotations

import pandas as pd

from yourtradinghelp.features.base import FeatureSpec, IndicatorContext, IndicatorError
from yourtradinghelp.features.registry import get_indicator


class FeatureStore:
    def __init__(self, bars: pd.DataFrame, ctx: IndicatorContext | None = None) -> None:
        self.bars = bars
        self.ctx = ctx or IndicatorContext()
        self._cache: dict[tuple[str, tuple[tuple[str, object], ...]], pd.DataFrame] = {}
        self.computed = 0  # number of real computations (tests check compute-once)

    def get(self, spec: FeatureSpec) -> pd.DataFrame:
        """Raw indicator outputs for `spec` (columns = the indicator's declared outputs)."""
        key = (spec.indicator, spec.params)
        if key not in self._cache:
            ind = get_indicator(spec.indicator, **spec.kwargs())
            if not ind.causal:
                raise IndicatorError(f"{spec.indicator} repaints (causal=False): display-only")
            self._cache[key] = ind.run(self.bars, self.ctx)
            self.computed += 1
        return self._cache[key]

    def frame(self, specs: list[FeatureSpec]) -> pd.DataFrame:
        """Bars plus one column per output, named `<alias>.<output>`."""
        parts = [self.bars]
        for s in specs:
            f = self.get(s).copy()
            f.columns = [s.col(c) for c in f.columns]
            parts.append(f)
        out = pd.concat(parts, axis=1)
        if out.columns.duplicated().any():
            dup = out.columns[out.columns.duplicated()].tolist()
            raise IndicatorError(f"duplicate feature columns {dup}: give each spec a unique alias")
        return out
