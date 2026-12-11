"""Build the LLM router from config (presets file next to `yourtradinghelp.yaml`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path

from yourtradinghelp.agents.llm.registry import ProviderRegistry, load_presets
from yourtradinghelp.agents.llm.routing import LLMRouter
from yourtradinghelp.agents.llm.types import Transport
from yourtradinghelp.agents.llm.usage import UsageTracker
from yourtradinghelp.core.config import Config
from yourtradinghelp.data.store import Store


def make_router(
    cfg: Config,
    config_dir: Path,
    store: Store | None,
    *,
    env: Mapping[str, str] | None = None,
    transport: Transport | None = None,
    clock: Callable[[], datetime] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> LLMRouter:
    presets = load_presets(config_dir / "llm_providers.yaml")
    reg = ProviderRegistry(cfg.llm, presets, env=env, transport=transport)
    usage = UsageTracker(store, cfg.llm.budget, **({"clock": clock} if clock else {}))
    return LLMRouter(cfg.llm, reg, usage, sleep=sleep) if sleep else LLMRouter(cfg.llm, reg, usage)
