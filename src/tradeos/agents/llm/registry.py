"""Provider presets, configured providers and model discovery (spec 6.8.6)."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml

from tradeos.agents.llm.demo import DemoAdapter
from tradeos.agents.llm.protocols.anthropic import AnthropicAdapter
from tradeos.agents.llm.protocols.azure import AzureAdapter
from tradeos.agents.llm.protocols.bedrock import BedrockAdapter
from tradeos.agents.llm.protocols.gemini import GeminiAdapter
from tradeos.agents.llm.protocols.openai import OpenAIAdapter
from tradeos.agents.llm.types import (
    Capabilities,
    LLMError,
    LLMRequest,
    ModelInfo,
    RawResponse,
    StructuredMode,
    Transport,
    UrllibTransport,
)
from tradeos.core.config import ConfigError, LlmCfg, LlmProviderCfg

PROTOCOLS = ("openai", "anthropic", "gemini", "bedrock", "azure", "demo")


class _Adapter(Protocol):
    def complete(self, model: str, req: LLMRequest, mode: StructuredMode) -> RawResponse: ...
    def list_models(self) -> list[ModelInfo]: ...


@dataclass
class Provider:
    id: str
    preset: str
    protocol: str
    adapter: _Adapter
    local: bool
    eu: bool
    structured: tuple[StructuredMode, ...]
    status: str  # ready | no_key
    key_env: str | None
    base_url: str | None
    seed: bool = False
    prices: dict[str, tuple[float, float]] = field(default_factory=dict)
    discovered: dict[str, ModelInfo] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)

    def capabilities(self, model: str) -> Capabilities:
        info = self.discovered.get(model)
        pin, pout = self.prices.get(model, (0.0, 0.0))
        if info is not None:
            pin = info.price_in if info.price_in is not None else pin
            pout = info.price_out if info.price_out is not None else pout
        ex = self.extras
        return Capabilities(
            structured=tuple(ex.get("structured", self.structured)),
            tools="tool_call" in ex.get("structured", self.structured),
            context_window=int(
                ex.get("context_window")
                or (info.context_window if info and info.context_window else 32_000)
            ),
            max_output=int(ex.get("max_output", 4096)),
            seed=bool(ex.get("seed", self.seed)),
            price_in=0.0 if self.local else pin,
            price_out=0.0 if self.local else pout,
        )


def load_presets(path: str | Path) -> dict[str, dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"LLM presets file not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    presets = raw.get("presets")
    if not isinstance(presets, dict) or not presets:
        raise ConfigError(f"{p}: no presets")
    for name, pr in presets.items():
        if pr.get("protocol") not in PROTOCOLS:
            raise ConfigError(f"{p}: preset {name!r} has unknown protocol {pr.get('protocol')!r}")
    return dict(presets)


def search_presets(presets: Mapping[str, Mapping[str, Any]], query: str = "") -> list[str]:
    q = query.lower().strip()
    return sorted(
        n for n, p in presets.items()
        if not q or q in n.lower() or q in str(p.get("group", "")).lower() or q in str(p.get("protocol", "")).lower()
    )  # fmt: skip


def _norm_id(i: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "_", i).upper()


class ProviderRegistry:
    """The configured providers, built from `llm.providers` and the preset catalog."""

    def __init__(
        self,
        cfg: LlmCfg,
        presets: Mapping[str, Mapping[str, Any]],
        *,
        env: Mapping[str, str] | None = None,
        transport: Transport | None = None,
        bedrock_client: Any = None,
    ) -> None:
        self.cfg, self.presets = cfg, presets
        self.env = os.environ if env is None else env
        self.transport = transport or UrllibTransport()
        self.bedrock_client = bedrock_client
        self.providers: dict[str, Provider] = {}
        for pc in cfg.providers:
            if pc.id in self.providers:
                raise ConfigError(f"llm.providers: duplicate id {pc.id!r}")
            self.providers[pc.id] = self._build(pc)
        if "demo" not in self.providers:  # the built-in template provider is always there
            self.providers["demo"] = self._build(LlmProviderCfg(id="demo", preset="demo"))

    def _build(self, pc: LlmProviderCfg) -> Provider:
        pr = self.presets.get(pc.preset)
        if pr is None:
            raise ConfigError(f"llm.providers {pc.id!r}: unknown preset {pc.preset!r}")
        protocol = str(pr["protocol"])
        key_env = pc.key_env if "key_env" in pc.model_fields_set else pr.get("key_env")
        if key_env is None and pc.preset == "custom_openai":
            key_env = f"TRADEOS_LLM_{_norm_id(pc.id)}_API_KEY"  # optional for custom endpoints
        required = pr.get("key_env") is not None
        key = self.env.get(key_env) if key_env else None
        status = "no_key" if (required and not key) else "ready"
        base = pc.base_url or pr.get("base_url")
        t = self.transport
        timeout = float(self.cfg.timeouts.get("request_s", 30))
        adapter: _Adapter
        if protocol == "openai":
            if not base:
                raise ConfigError(f"llm.providers {pc.id!r}: base_url is required")
            adapter = OpenAIAdapter(t, base_url=base, api_key=key, timeout=timeout)
        elif protocol == "anthropic":
            adapter = AnthropicAdapter(
                t, base_url=base or "https://api.anthropic.com", api_key=key, timeout=timeout
            )
        elif protocol == "gemini":
            adapter = GeminiAdapter(
                t,
                base_url=base or "https://generativelanguage.googleapis.com",
                api_key=key,
                timeout=timeout,
            )
        elif protocol == "azure":
            if not base:
                raise ConfigError(
                    f"llm.providers {pc.id!r}: azure needs base_url (the resource endpoint)"
                )
            adapter = AzureAdapter(
                t,
                base_url=base,
                api_key=key,
                timeout=timeout,
                api_version=pc.api_version or "2024-10-21",
            )
        elif protocol == "bedrock":
            adapter = BedrockAdapter(self.bedrock_client)
        else:
            adapter = DemoAdapter()
        extras = dict(pc.model_extra or {})
        raw_prices = {**dict(pr.get("prices") or {}), **dict(extras.pop("prices", {}) or {})}
        return Provider(
            id=pc.id, preset=pc.preset, protocol=protocol, adapter=adapter,
            local=bool(pr.get("local", False)), eu=bool(pr.get("eu", False)),
            structured=tuple(pr.get("structured", ["json_mode"])), status=status, key_env=key_env,
            base_url=base, seed=bool(pr.get("seed", False)),
            prices={k: (float(v[0]), float(v[1])) for k, v in raw_prices.items()}, extras=extras,
        )  # fmt: skip

    def get(self, pid: str) -> Provider:
        try:
            return self.providers[pid]
        except KeyError:
            raise ConfigError(
                f"unknown LLM provider {pid!r}; configured: {sorted(self.providers)}"
            ) from None

    def discover(self, pid: str) -> list[ModelInfo]:
        """Settings -> Providers -> List models: ask the provider's model endpoint."""
        p = self.get(pid)
        if p.status != "ready":
            raise LLMError("no_key", f"provider {pid!r} has no key ({p.key_env})")
        models = p.adapter.list_models()
        p.discovered = {m.id: m for m in models}
        return models
