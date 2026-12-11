"""Strategy auto-discovery and key parsing (spec 6.3).

A key is `<id>@<p1>_<p2>...`: the values follow the params model's field order, so
`sma_cross@20_50` is `SmaCross(fast=20, slow=50)`.
"""

from __future__ import annotations

import importlib
import pkgutil
import re

import yourtradinghelp.strategies as pkg
from yourtradinghelp.strategies import base
from yourtradinghelp.strategies.base import Strategy, StrategyError

_discovered = False


def discover() -> None:
    """Import every module under strategies/ once so `@register` runs."""
    global _discovered
    if _discovered:
        return
    for m in pkgutil.walk_packages(pkg.__path__, prefix=f"{pkg.__name__}."):
        if not m.ispkg and not m.name.endswith((".base", ".registry")):
            importlib.import_module(m.name)
    _discovered = True


def list_strategies() -> list[type[Strategy]]:
    discover()
    return sorted(base.registry().values(), key=lambda c: (c.family, c.id))


def get_strategy(key: str) -> Strategy:
    """Instantiate from a key such as `sma_cross@20_50` or a bare id (defaults)."""
    discover()
    sid, _, rest = key.partition("@")
    cls = base.registry().get(sid)
    if cls is None:
        raise StrategyError(f"unknown strategy {sid!r}; known: {sorted(base.registry())}")
    fields = list(cls.params_model.model_fields)
    # a value like `h1` is the int 1 with a readable prefix (spec key `lgbm_direction@h1`)
    vals = [re.sub(r"^[A-Za-z]+(?=\d)", "", v) for v in rest.split("_")] if rest else []
    if len(vals) > len(fields):
        raise StrategyError(f"{key}: {sid} takes at most {len(fields)} parameters {fields}")
    try:
        return cls(**dict(zip(fields, vals, strict=False)))
    except ValueError as e:
        raise StrategyError(f"{key}: {e}") from e
