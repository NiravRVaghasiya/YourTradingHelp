"""Model-agnostic LLM layer (spec 6.8.6): adapter contracts, cascade, routing, limits. No socket."""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from yourtradinghelp.agents.llm.fake import FakeTransport, Faults, oracle_handler
from yourtradinghelp.agents.llm.protocols.anthropic import AnthropicAdapter
from yourtradinghelp.agents.llm.protocols.azure import AzureAdapter
from yourtradinghelp.agents.llm.protocols.bedrock import BedrockAdapter
from yourtradinghelp.agents.llm.protocols.gemini import GeminiAdapter
from yourtradinghelp.agents.llm.protocols.openai import OpenAIAdapter
from yourtradinghelp.agents.llm.registry import (
    UNKNOWN_PRICE,
    ProviderRegistry,
    load_presets,
    search_presets,
)
from yourtradinghelp.agents.llm.routing import LLMRouter, TokenBucket
from yourtradinghelp.agents.llm.structured import structured_call
from yourtradinghelp.agents.llm.types import Capabilities, LLMError, LLMRequest
from yourtradinghelp.agents.llm.usage import UsageTracker
from yourtradinghelp.core.config import LlmCfg

PRESETS = load_presets(Path(__file__).resolve().parents[2] / "config" / "llm_providers.yaml")


class Ping(BaseModel):
    ok: bool


def req() -> LLMRequest:
    return LLMRequest(system="s", user="AGENT: probe\nCONTEXT_JSON:\n{}", max_tokens=50)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> None:
        raise AssertionError("network used")

    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "create_connection", boom)


def make_adapter(kind: str, faults: Faults | None = None) -> tuple[Any, FakeTransport, str]:
    t = FakeTransport(faults or oracle_handler)
    if kind == "openai":
        return OpenAIAdapter(t, base_url="https://x.test/v1", api_key="k"), t, "gpt-x"
    if kind == "anthropic":
        return AnthropicAdapter(t, base_url="https://a.test", api_key="k"), t, "claude-x"
    if kind == "gemini":
        return GeminiAdapter(t, base_url="https://g.test", api_key="k"), t, "gem-x"
    raise ValueError(kind)


CAPS = {
    "openai": Capabilities(structured=("json_schema", "tool_call", "json_mode")),
    "anthropic": Capabilities(structured=("tool_call",)),
    "gemini": Capabilities(structured=("json_schema", "json_mode")),
}
KINDS = ["openai", "anthropic", "gemini"]


# ---- request shapes ---------------------------------------------------------------------------
def test_openai_uses_json_schema_then_sends_bearer() -> None:
    a, t, m = make_adapter("openai")
    r = structured_call(a, m, CAPS["openai"], req(), Ping)
    assert r.mode == "json_schema" and r.value == Ping(ok=True)
    _, _, headers, body = t.calls[0]
    assert (
        headers["Authorization"] == "Bearer k" and body["response_format"]["type"] == "json_schema"
    )
    assert body["temperature"] == 0 and "seed" not in body  # caps.seed False: no seed sent


def test_anthropic_forces_a_tool_and_caches_the_system_prompt() -> None:
    a, t, m = make_adapter("anthropic")
    r = structured_call(a, m, CAPS["anthropic"], req(), Ping)
    assert r.mode == "tool_call" and r.value.ok is True  # type: ignore[attr-defined]
    _, url, headers, body = t.calls[0]
    assert (
        url.endswith("/v1/messages")
        and headers["x-api-key"] == "k"
        and "anthropic-version" in headers
    )
    assert body["tool_choice"] == {"type": "tool", "name": "Ping"}
    assert body["system"][0]["cache_control"]["type"] == "ephemeral"


def test_gemini_sends_response_schema_without_unsupported_keywords() -> None:
    a, t, m = make_adapter("gemini")
    r = structured_call(a, m, CAPS["gemini"], req(), Ping)
    assert r.mode == "json_schema"
    body = t.calls[0][3]
    assert t.calls[0][1].endswith("/v1beta/models/gem-x:generateContent")
    schema = body["generationConfig"]["responseSchema"]
    assert "additionalProperties" not in str(schema) and "title" not in str(schema)
    assert t.calls[0][2]["x-goog-api-key"] == "k"


def test_azure_uses_deployment_url_and_api_key_header() -> None:
    t = FakeTransport()
    a = AzureAdapter(
        t, base_url="https://res.openai.azure.com", api_key="k", api_version="2024-10-21"
    )
    r = structured_call(a, "my-deploy", CAPS["openai"], req(), Ping)
    assert r.value == Ping(ok=True)  # type: ignore[comparison-overlap]
    _, url, headers, _ = t.calls[0]
    assert "/openai/deployments/my-deploy/chat/completions?api-version=2024-10-21" in url
    assert headers == {"api-key": "k"}


class FakeBedrock:
    def __init__(self, raises: Exception | None = None) -> None:
        self.raises, self.calls = raises, []  # type: ignore[var-annotated]

    def converse(self, **kw: Any) -> dict[str, Any]:
        self.calls.append(kw)
        if self.raises:
            raise self.raises
        tool = kw["toolConfig"]["tools"][0]["toolSpec"]["name"]
        return {"output": {"message": {"content": [{"toolUse": {"name": tool, "input": {"ok": True}}}]}},
                "usage": {"inputTokens": 5, "outputTokens": 2}, "stopReason": "tool_use"}  # fmt: skip


def test_bedrock_converse_tool_call_and_error_mapping() -> None:
    c = FakeBedrock()
    r = structured_call(BedrockAdapter(c), "anthropic.claude", CAPS["anthropic"], req(), Ping)
    assert r.value == Ping(ok=True) and c.calls[0]["toolConfig"]["toolChoice"] == {
        "tool": {"name": "Ping"}
    }  # type: ignore[comparison-overlap]

    class Throttle(Exception):
        response = {"Error": {"Code": "ThrottlingException"}}

    with pytest.raises(LLMError) as ei:
        structured_call(
            BedrockAdapter(FakeBedrock(Throttle())), "m", CAPS["anthropic"], req(), Ping
        )
    assert ei.value.kind == "rate_limit"


# ---- adapter contract: success, 429, 5xx, timeout, malformed JSON, refusal ------------------------
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("fault", "kind_expected"),
    [
        ("429", "rate_limit"),
        ("500", "server"),
        ("timeout", "timeout"),
        ("refusal", "refusal"),
        ("empty", "empty"),
        ("401", "auth"),
    ],
)
def test_adapter_error_kinds(kind: str, fault: str, kind_expected: str) -> None:
    f = Faults().script("test", fault)
    a, _, m = make_adapter(kind, f)
    with pytest.raises(LLMError) as ei:
        structured_call(a, m, CAPS[kind], req(), Ping)
    assert ei.value.kind == kind_expected
    if fault == "429":
        assert ei.value.retry_after == 1.0


@pytest.mark.parametrize("kind", KINDS)
def test_malformed_json_gets_one_repair_call(kind: str) -> None:
    f = Faults().script("test", "malformed")  # first reply invalid, the repair reply is fine
    a, t, m = make_adapter(kind, f)
    r = structured_call(a, m, CAPS[kind], req(), Ping)
    assert r.attempts == 2 and r.value == Ping(ok=True)  # type: ignore[comparison-overlap]
    assert "invalid" in str(t.calls[1][3])


@pytest.mark.parametrize("kind", KINDS)
def test_two_invalid_replies_raise_schema(kind: str) -> None:
    f = Faults().script("test", "garbage", "garbage")
    a, _, m = make_adapter(kind, f)
    with pytest.raises(LLMError) as ei:
        structured_call(a, m, CAPS[kind], req(), Ping)
    assert ei.value.kind == "schema"


def test_unsupported_mode_drops_to_the_next_mode() -> None:
    f = Faults().script("test", "unsupported")
    a, t, m = make_adapter("openai", f)
    r = structured_call(a, m, CAPS["openai"], req(), Ping)
    assert r.mode == "tool_call" and "tools" in t.calls[1][3]  # type: ignore[operator]


def test_model_discovery() -> None:
    a, _, _ = make_adapter("openai")
    models = a.list_models()
    assert models[0].id == "fake-small" and models[0].context_window == 32000
    assert models[0].price_in == pytest.approx(0.2) and models[0].price_out == pytest.approx(0.6)
    g, _, _ = make_adapter("gemini")
    assert g.list_models()[0].id == "fake-flash"


# ---- presets and registry -----------------------------------------------------------------------
def test_presets_cover_the_spec_groups() -> None:
    assert len(PRESETS) >= 40
    for name in (
        "openai",
        "anthropic",
        "gemini",
        "bedrock",
        "azure_openai",
        "ollama",
        "openrouter",
        "groq",
        "demo",
        "custom_openai",
    ):
        assert name in PRESETS
    assert search_presets(PRESETS, "eu") and "ollama" in search_presets(PRESETS, "local")
    assert {p["protocol"] for p in PRESETS.values()} == {
        "openai",
        "anthropic",
        "gemini",
        "bedrock",
        "azure",
        "demo",
    }


# ---- routing ------------------------------------------------------------------------------------
class Clock:
    def __init__(self) -> None:
        self.t, self.slept = 1000.0, []  # type: ignore[var-annotated]

    def __call__(self) -> float:
        return self.t

    def sleep(self, d: float) -> None:
        self.slept.append(d)
        self.t += d


def cfg_of(**over: Any) -> LlmCfg:
    base: dict[str, Any] = {
        "providers": [
            {"id": "gemini", "preset": "gemini"},
            {"id": "groq", "preset": "groq"},
            {"id": "local", "preset": "ollama"},
        ],
        "aliases": {
            "fast": ["gemini/flash", "groq/small", "local/tiny"],
            "strong": ["gemini/pro", "local/big"],
        },
        "limits": {},
    }
    return LlmCfg.model_validate({**base, **over})


def router_of(
    cfg: LlmCfg,
    handler: Any = None,
    env: dict[str, str] | None = None,
    usage: UsageTracker | None = None,
) -> tuple[LLMRouter, FakeTransport, Clock]:
    clock = Clock()
    t = FakeTransport(handler or oracle_handler)
    reg = ProviderRegistry(
        cfg,
        PRESETS,
        env={"GEMINI_API_KEY": "g", "GROQ_API_KEY": "q"} if env is None else env,
        transport=t,
    )
    use = usage or UsageTracker(None, cfg.budget)
    return LLMRouter(cfg, reg, use, clock=clock, sleep=clock.sleep, max_retries=1), t, clock


def ping(r: LLMRouter, agent: str = "analyst") -> tuple[Any, Any]:
    return r.call(agent, Ping, req())


def test_first_available_provider_is_used() -> None:
    r, t, _ = router_of(cfg_of())
    out, step = ping(r)
    assert out == Ping(ok=True) and step.provider_id == "gemini" and step.status == "ok"
    assert step.model_requested == "flash" and step.structured_mode == "json_schema"
    # no price is known for this cloud model: the cap counts it at UNKNOWN_PRICE, never at 0
    pin, pout = UNKNOWN_PRICE
    assert step.cost == pytest.approx((step.input_tokens * pin + step.output_tokens * pout) / 1e6)
    assert step.cost > 0


def test_fallback_across_providers_on_429_5xx_and_timeout() -> None:
    f = (
        Faults()
        .script("generativelanguage", "429", "429", "500")
        .script("groq", "timeout", "timeout")
    )
    r, t, clock = router_of(cfg_of(), f)
    out, step = ping(r)
    assert (
        step.provider_id == "local"
        and step.status == "fallback"
        and step.fallback_from == "gemini/flash"
    )
    assert out == Ping(ok=True)
    assert clock.slept  # backoff, and Retry-After of 1 s was respected for the 429
    assert 1.0 in clock.slept


def test_chain_exhausted_gives_the_template_never_an_error() -> None:
    f = (
        Faults()
        .script("generativelanguage", *["500"] * 5)
        .script("groq", *["500"] * 5)
        .script("localhost", *["500"] * 5)
    )
    r, _, _ = router_of(cfg_of(), f)
    out, step = ping(r)
    assert out == Ping(ok=True) and step.status == "template" and step.provider_id == "demo"


def test_schema_failure_moves_to_the_next_model() -> None:
    f = Faults().script("generativelanguage", "garbage", "garbage")
    r, _, _ = router_of(cfg_of(), f)
    _, step = ping(r)
    assert step.provider_id == "groq" and step.fallback_from == "gemini/flash"


def test_circuit_breaker_opens_after_five_failures_and_closes_after_cooldown() -> None:
    f = Faults().script("generativelanguage", *["500"] * 40)
    r, t, clock = router_of(
        cfg_of(circuit_breaker={"failures": 5, "window_s": 120, "cooldown_s": 600}), f
    )
    r.max_retries = 0
    for _ in range(5):
        ping(r)
    row = r.route_table(["analyst"])[0]["chain"][0]
    assert row["skip"] == "circuit open (degraded)"
    n = f.seen["generativelanguage"]
    ping(r)
    assert f.seen["generativelanguage"] == n  # skipped without a call
    clock.t += 601
    assert r.route_table(["analyst"])[0]["chain"][0]["skip"] is None


def test_requests_per_minute_limit_waits_instead_of_failing() -> None:
    clock = Clock()
    b = TokenBucket(2, clock, clock.sleep)  # 2 per minute: capacity 2
    assert b.acquire() == 0 and b.acquire() == 0
    waited = b.acquire()
    assert waited == pytest.approx(30.0) and clock.slept == [pytest.approx(30.0)]


def test_router_applies_rpm_limit_per_provider() -> None:
    r, _, clock = router_of(cfg_of(limits={"gemini": {"rpm": 1}}))
    ping(r)
    ping(r)
    assert any(s >= 59 for s in clock.slept)


def test_daily_request_cap_skips_the_provider() -> None:
    cfg = cfg_of(limits={"gemini": {"rpd": 2}})
    r, _, _ = router_of(cfg)
    ping(r)
    ping(r)
    _, step = ping(r)
    assert step.provider_id == "groq"
    assert r.route_table(["analyst"])[0]["chain"][0]["skip"] == "daily request cap reached"


def test_local_only_blocks_every_cloud_provider() -> None:
    r, t, _ = router_of(cfg_of(local_only=True))
    _, step = ping(r)
    assert step.provider_id == "local"
    assert all("localhost" in u for u in t.urls())
    tbl = r.route_table(["analyst"])[0]["chain"]
    assert tbl[0]["skip"] == "blocked by local_only" and tbl[1]["skip"] == "blocked by local_only"


def test_allowed_providers_limits_cloud_use() -> None:
    r, _, _ = router_of(cfg_of(allowed_providers=["groq"]))
    _, step = ping(r)
    assert step.provider_id == "groq"


def test_missing_key_and_placeholder_models_are_skipped() -> None:
    cfg = cfg_of(aliases={"fast": ["gemini/<flash id>", "groq/small"]})
    r, _, _ = router_of(cfg, env={})
    tbl = r.route_table(["analyst"])[0]
    assert tbl["chain"][0]["skip"] == "model not set (placeholder)"
    assert tbl["chain"][1]["skip"] == "no key (GROQ_API_KEY)" and tbl["uses"] == "template"


def test_per_agent_override_and_default_strong_alias() -> None:
    r, _, _ = router_of(cfg_of(agents={"risk": "local/tiny"}))
    assert (
        r.alias_for("critic") == "strong"
        and r.alias_for("brief") == "strong"
        and r.alias_for("analyst") == "fast"
    )
    _, step = ping(r, "risk")
    assert step.provider_id == "local" and step.alias == "local/tiny"


def test_monthly_cap_skips_paid_providers_but_keeps_local() -> None:
    cfg = cfg_of(
        budget={
            "monthly_cap": 1,
            "currency": "PLN",
            "usd_rate": 4.0,
            "on_cap": "local_then_template",
        }
    )
    usage = UsageTracker(None, cfg.budget)
    usage._upsert_daily("gemini", "flash", 1, 0, 0, 0.30)  # 0.30 USD x 4 = 1.2 PLN >= 1
    r, _, _ = router_of(cfg, usage=usage)
    _, step = ping(r)
    assert usage.monthly_capped() and step.provider_id == "local"
    tbl = r.route_table(["analyst"])[0]["chain"]
    assert tbl[0]["skip"] == "monthly cap reached"


def test_cost_comes_from_the_price_table_and_local_is_free() -> None:
    cfg = cfg_of(providers=[{"id": "gemini", "preset": "gemini", "prices": {"flash": [1.0, 2.0]}}, {"id": "local", "preset": "ollama"}],
                 aliases={"fast": ["gemini/flash"], "strong": ["local/big"]})  # fmt: skip
    r, _, _ = router_of(cfg)
    _, s1 = ping(r)
    assert (
        s1.cost == pytest.approx((s1.input_tokens * 1.0 + s1.output_tokens * 2.0) / 1e6)
        and s1.cost > 0
    )
    _, s2 = ping(r, "critic")
    assert s2.provider_id == "local" and s2.cost == 0.0


def test_probe_reports_mode_and_latency() -> None:
    r, _, _ = router_of(cfg_of())
    res = r.probe("gemini", "flash")
    assert res["ok"] and res["mode"] == "json_schema"
    assert r.probe("groq", "x")["ok"]
    r2, _, _ = router_of(cfg_of(), env={})
    assert not r2.probe("gemini", "flash")["ok"]


def test_discovery_updates_capabilities() -> None:
    cfg = cfg_of()
    r, _, _ = router_of(cfg)
    models = r.reg.discover("groq")
    assert models and r.reg.get("groq").capabilities("fake-small").context_window == 32000


def test_demo_provider_alone_answers_offline() -> None:
    cfg = LlmCfg.model_validate(
        {"providers": [{"id": "demo", "preset": "demo"}], "aliases": {"fast": ["demo/template"]}}
    )
    r, t, _ = router_of(cfg)
    out, step = ping(r)
    assert out == Ping(ok=True) and step.provider_id == "demo" and step.cost == 0.0 and not t.calls
