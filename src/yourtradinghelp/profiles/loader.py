"""Load `config/profiles.yaml` and check each profile against the strategy registry."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from yourtradinghelp.core.config import ConfigError
from yourtradinghelp.profiles.model import Profile


def check_strategies(p: Profile) -> None:
    """Every strategy key must exist and match the profile's style and asset class (6.9)."""
    from yourtradinghelp.strategies.base import StrategyError
    from yourtradinghelp.strategies.registry import get_strategy

    for key in p.strategies:
        try:
            s = get_strategy(key)
        except StrategyError as e:
            raise ConfigError(f"profile {p.id}: {e}") from e
        if p.style not in s.styles:
            raise ConfigError(f"profile {p.id}: strategy {key} is not a {p.style} strategy")
        if p.asset_class not in s.asset_classes:
            raise ConfigError(f"profile {p.id}: strategy {key} does not trade {p.asset_class}")


def load_profiles(path: str | Path) -> dict[str, Profile]:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"profiles file not found: {p}")
    raw = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("profiles", {})
    out: dict[str, Profile] = {}
    try:
        for pid, body in raw.items():
            out[pid] = Profile.model_validate({**body, "id": pid})
    except ValidationError as e:
        raise ConfigError(f"{p}: {e}") from e
    for prof in out.values():
        check_strategies(prof)
    return out
