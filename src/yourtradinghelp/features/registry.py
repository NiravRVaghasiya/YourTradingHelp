"""Indicator discovery and lookup (spec 6.2.1)."""

from __future__ import annotations

import importlib
import pkgutil

from yourtradinghelp.features import base
from yourtradinghelp.features.base import Indicator, IndicatorError

# Modules under features/ that define indicators (style/ and markets/ packs arrive later).
_MODULES = [
    "trend",
    "momentum",
    "volatility",
    "volume",
    "pro",
    "underrated",
    "community",
    "intraday",
    "swing",
    "position",
    "equity",
    "breadth",
    "fx",
    "crypto",
    "commodity",
]
_discovered = False


def discover() -> None:
    """Import every indicator module once so `@register_indicator` runs."""
    global _discovered
    if _discovered:
        return
    pkg = importlib.import_module("yourtradinghelp.features")
    names = {m.name for m in pkgutil.iter_modules(pkg.__path__)}
    for m in _MODULES:
        if m in names:
            importlib.import_module(f"yourtradinghelp.features.{m}")
    _discovered = True


def get_indicator(indicator_id: str, **params: object) -> Indicator:
    discover()
    try:
        return base.registry()[indicator_id](**params)
    except KeyError:
        raise IndicatorError(f"unknown indicator {indicator_id!r}") from None


def list_indicators(pack: str | None = None, category: str | None = None) -> list[type[Indicator]]:
    discover()
    items = sorted(base.registry().values(), key=lambda c: (c.pack, c.category, c.id))
    return [
        c
        for c in items
        if (pack is None or c.pack == pack) and (category is None or c.category == category)
    ]
