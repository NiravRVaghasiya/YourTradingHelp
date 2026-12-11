"""Provider presets, configured providers and model discovery (spec 6.8.6)."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml

from yourtradinghelp.agents.llm.demo import DemoAdapter
from yourtradinghelp.agents.llm.protocols.anthropic import AnthropicAdapter
from yourtradinghelp.agents.llm.protocols.azure import AzureAdapter
from yourtradinghelp.agents.llm.protocols.bedrock import BedrockAdapter
from yourtradinghelp.agents.llm.protocols.gemini import GeminiAdapter
from yourtradinghelp.agents.llm.protocols.openai import OpenAIAdapter
from yourtradinghelp.agents.llm.types import (
    Capabilities,
    LLMError,
    LLMRequest,
    ModelInfo,
    RawResponse,
    StructuredMode,
    Transport,
    UrllibTransport,
)
from yourtradinghelp.core.config import ConfigError, LlmCfg, LlmProviderCfg

PROTOCOLS = ("openai", "anthropic", "gemini", "bedrock", "azure", "demo")
# USD per million tokens for a cloud model whose price is unknown, so the monthly cap still counts
# it (D167). shortcut: one rough mid-range figure; set `prices` per provider for real numbers.
UNKNOWN_PRICE = (1.0, 5.0)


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
        priced = model in self.prices or (info is not None and info.price_in is not None)
        free = self.local or self.protocol == "demo"
        pin, pout = self.prices.get(model, (0.0, 0.0) if priced or free else UNKNOWN_PRICE)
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


# Auto-pick (D166): with a key but no model set, choose one from the provider's own model list.
_NOT_CHAT = (
    "embed", "tts", "audio", "realtime", "transcribe", "whisper", "image", "imagen", "veo", "dall-e",
    "moderation", "guard", "rerank", "search", "computer-use", "codex", "codestral", "vision",
    "pixtral", "learnlm", "gemma", "aqa", "live", "robotics", "davinci", "babbage", "instruct",
    "-pro", "deep-research", "ocr",
)  # fmt: skip
_FAST = ("flash-lite", "haiku", "-mini", "nano", "instant", "small", "8b", "-lite", "ministral")
_PREFER = {
    "fast": ("flash-lite", "haiku", "-mini", "nano", "instant", "small", "8b"),
    "strong": ("sonnet", "flash", "gpt-", "120b", "70b", "large", "medium"),
}


def pick_model(ids: list[str], tier: str) -> str | None:
    """The model an agent of `tier` (fast | strong) uses when none is configured: the first name
    pattern of the tier that matches, then stable over preview, newest version, shortest id.
    shortcut: name patterns, not benchmarks; a pick can be overridden in Settings, Routing."""
    chat = [i for i in ids if not any(w in i.lower() for w in _NOT_CHAT)]
    if tier != "fast":
        chat = [i for i in chat if not any(w in i.lower() for w in _FAST)] or chat
    if not chat:
        return None
    prefs = _PREFER["fast" if tier == "fast" else "strong"]

    def key(i: str) -> tuple[int, bool, float, int, str]:
        low = i.lower()
        rank = next((n for n, w in enumerate(prefs) if w in low), len(prefs))
        ver = re.search(r"(\d+(?:\.\d+)?)", low.split("/")[-1])
        return (
            rank,
            "preview" in low or "exp" in low,
            -float(ver.group(1)) if ver else 0.0,
            len(i),
            i,
        )

    return min(chat, key=key)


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
        # a preset whose API key is set needs no entry in llm.providers (D166): one key is enough
        used = {p.preset for p in self.providers.values()}
        for name, pr in presets.items():
            k = pr.get("key_env")
            ai_key = k and (str(k).endswith("_API_KEY") or k == "HF_TOKEN")  # not GITHUB_TOKEN
            if ai_key and self.env.get(str(k)) and name not in used:
                if name not in self.providers:
                    self.providers[name] = self._build(LlmProviderCfg(id=name, preset=name))
        self._auto: dict[tuple[str, str], tuple[float, str | None]] = {}
        if "demo" not in self.providers:  # the built-in template provider is always there
            self.providers["demo"] = self._build(LlmProviderCfg(id="demo", preset="demo"))

    def _build(self, pc: LlmProviderCfg) -> Provider:
        pr = self.presets.get(pc.preset)
        if pr is None:
            raise ConfigError(f"llm.providers {pc.id!r}: unknown preset {pc.preset!r}")
        protocol = str(pr["protocol"])
        key_env = pc.key_env if "key_env" in pc.model_fields_set else pr.get("key_env")
        if key_env is None and pc.preset == "custom_openai":
            key_env = (
                f"YOURTRADINGHELP_LLM_{_norm_id(pc.id)}_API_KEY"  # optional for custom endpoints
            )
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

    def auto_model(self, pid: str, tier: str, retry_s: float = 600.0) -> str | None:
        """`pick_model` over the provider's model list, cached; a failed listing is retried later."""
        hit = self._auto.get((pid, tier))
        if hit and (hit[1] is not None or time.monotonic() - hit[0] < retry_s):
            return hit[1]
        try:
            known = list(self.providers[pid].discovered)  # listed already for the other tier
            model = pick_model(known or [m.id for m in self.discover(pid)], tier)
        except Exception:  # noqa: BLE001 - no model means the next provider or the template
            model = None
        self._auto[(pid, tier)] = (time.monotonic(), model)
        return model

    def discover(self, pid: str) -> list[ModelInfo]:
        """Settings -> Providers -> List models: ask the provider's model endpoint."""
        p = self.get(pid)
        if p.status != "ready":
            raise LLMError("no_key", f"provider {pid!r} has no key ({p.key_env})")
        models = p.adapter.list_models()
        p.discovered = {m.id: m for m in models}
        return models
