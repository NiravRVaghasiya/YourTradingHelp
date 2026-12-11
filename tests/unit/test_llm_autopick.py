"""One AI key is enough (D166): presets with a key are added, and a model is picked from the
provider's own model list when every configured model is a placeholder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from yourtradinghelp.agents.llm.fake import FakeTransport, oracle_handler
from yourtradinghelp.agents.llm.registry import ProviderRegistry, load_presets, pick_model
from yourtradinghelp.agents.llm.routing import LLMRouter
from yourtradinghelp.agents.llm.types import HttpResponse
from yourtradinghelp.agents.llm.usage import UsageTracker
from yourtradinghelp.core.config import LlmCfg

PRESETS = load_presets(Path(__file__).resolve().parents[2] / "config" / "llm_providers.yaml")

GEMINI = [
    "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.5-pro", "gemini-3.0-flash",
    "gemini-3.0-flash-lite", "gemini-3.0-flash-lite-preview-09-2026", "gemini-3.0-pro-preview",
    "gemini-2.5-flash-preview-tts", "gemini-embedding-001", "imagen-4.0-generate-001",
    "gemma-3-27b-it", "gemini-2.5-flash-native-audio-latest", "veo-3.0-generate-001",
]  # fmt: skip
ANTHROPIC = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-sonnet-4-5-20250929",
             "claude-3-5-haiku-20241022"]  # fmt: skip
OPENAI = [
    "gpt-5.2", "gpt-5.2-2025-12-11", "gpt-5.2-chat-latest", "gpt-5-mini", "gpt-5-nano", "gpt-4.1",
    "gpt-4.1-mini", "o3", "o3-pro", "o4-mini", "gpt-5.1-codex", "text-embedding-3-large",
    "gpt-image-1", "omni-moderation-latest", "tts-1", "whisper-1", "gpt-realtime", "davinci-002",
]  # fmt: skip
GROQ = ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "openai/gpt-oss-120b",
        "openai/gpt-oss-20b", "whisper-large-v3", "meta-llama/llama-guard-4-12b", "playai-tts"]  # fmt: skip


def test_picks_a_fast_and_a_strong_chat_model_per_provider() -> None:
    assert (pick_model(GEMINI, "fast"), pick_model(GEMINI, "strong")) == (
        "gemini-3.0-flash-lite",
        "gemini-3.0-flash",
    )
    assert (pick_model(ANTHROPIC, "fast"), pick_model(ANTHROPIC, "strong")) == (
        "claude-haiku-5-5",
        "claude-sonnet-5-5",
    )
    assert (pick_model(OPENAI, "fast"), pick_model(OPENAI, "strong")) == ("gpt-5-mini", "gpt-5.2")
    assert (pick_model(GROQ, "fast"), pick_model(GROQ, "strong")) == (
        "llama-3.1-8b-instant",
        "openai/gpt-oss-120b",
    )
    assert pick_model(["text-embedding-3-small", "tts-1"], "fast") is None  # nothing to chat with


def _models(url: str, headers: dict[str, str], body: dict[str, Any] | None) -> HttpResponse:
    if body is None and url.endswith("/v1beta/models"):  # Gemini's model list
        return HttpResponse(200, {"models": [{"name": f"models/{m}"} for m in GEMINI]})
    return oracle_handler(url, headers, body)


def test_one_gemini_key_and_placeholder_chains_still_reach_a_model() -> None:
    cfg = LlmCfg.model_validate({
        "providers": [  # no gemini entry at all; a keyless LAN endpoint is never listed
            {"id": "local", "preset": "ollama"},
            {"id": "box", "preset": "custom_openai", "base_url": "http://10.0.0.9/v1"},
        ],
        "aliases": {"fast": ["gemini/<flash-lite id>"], "strong": ["gemini/<flash id>"]},
        "agents": {"critic": "strong"},
    })  # fmt: skip
    t = FakeTransport(_models)
    reg = ProviderRegistry(
        cfg, PRESETS, env={"GEMINI_API_KEY": "g", "GITHUB_TOKEN": "x"}, transport=t
    )
    assert "gemini" in reg.providers and "github_models" not in reg.providers  # *_API_KEY only
    r = LLMRouter(cfg, reg, UsageTracker(None, cfg.budget))
    table = {row["agent"]: row["uses"] for row in r.route_table(["analyst", "critic"])}
    assert table == {"analyst": "gemini/gemini-3.0-flash-lite", "critic": "gemini/gemini-3.0-flash"}
    gets = [c for c in t.calls if c[0] == "GET"]
    assert len(gets) == 1  # the model list is asked once and cached


def test_no_key_still_falls_back_to_the_template_without_network() -> None:
    cfg = LlmCfg.model_validate({"aliases": {"fast": ["gemini/<flash-lite id>"]}})
    t = FakeTransport(_models)
    r = LLMRouter(
        cfg, ProviderRegistry(cfg, PRESETS, env={}, transport=t), UsageTracker(None, cfg.budget)
    )
    assert r.route_table(["analyst"])[0]["uses"] == "template" and t.calls == []
