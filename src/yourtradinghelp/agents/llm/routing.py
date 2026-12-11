"""Aliases, fallback chains, rate limits, circuit breakers, caps and `local_only` (spec 6.8.6).

    agent -> alias ("fast") -> chain of provider/model -> structured cascade -> adapter -> HTTP
                 429 / 5xx / timeout / refusal / empty / schema failure -> next entry
                 chain exhausted -> the agent's template (never fails)

Time and sleep are injected, so every limit and breaker is tested with no real waiting.
"""

from __future__ import annotations

import random
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from yourtradinghelp.agents.llm.registry import Provider, ProviderRegistry
from yourtradinghelp.agents.llm.structured import structured_call
from yourtradinghelp.agents.llm.types import RETRYABLE, LLMError, LLMRequest
from yourtradinghelp.agents.llm.usage import StepRecord, UsageTracker, call_cost
from yourtradinghelp.core.config import LlmCfg

DEFAULT_ALIAS: dict[str, str] = {
    "critic": "strong",
    "brief": "strong",
    "orchestrator": "strong",
    "judge": "judge",
}  # every other agent uses `fast` (spec 6.8.6)
NOT_COUNTED = {"capped", "no_key", "blocked"}


class TokenBucket:
    """Requests-per-minute limiter. `acquire` sleeps (via the injected sleep) instead of failing."""

    def __init__(
        self, per_minute: float, clock: Callable[[], float], sleep: Callable[[float], None]
    ) -> None:
        self.rate = max(per_minute, 0.001) / 60.0
        self.capacity = max(per_minute, 1.0)
        self.tokens = self.capacity
        self.clock, self.sleep = clock, sleep
        self.last = clock()
        self.lock = threading.Lock()

    def acquire(self) -> float:
        waited = 0.0
        while True:
            with self.lock:
                now = self.clock()
                self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
                self.last = now
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return waited
                need = (1.0 - self.tokens) / self.rate
            self.sleep(need)
            waited += need


class TokenWindow:
    """Tokens-per-minute limiter over a sliding 60 s window."""

    def __init__(
        self, per_minute: float, clock: Callable[[], float], sleep: Callable[[float], None]
    ) -> None:
        self.limit, self.clock, self.sleep = per_minute, clock, sleep
        self.events: deque[tuple[float, int]] = deque()
        self.lock = threading.Lock()

    def wait_for(self, tokens: int) -> None:
        while True:
            with self.lock:
                now = self.clock()
                while self.events and now - self.events[0][0] >= 60.0:
                    self.events.popleft()
                used = sum(t for _, t in self.events)
                if used + tokens <= self.limit or not self.events:
                    return
                need = 60.0 - (now - self.events[0][0])
            self.sleep(max(need, 0.001))

    def add(self, tokens: int) -> None:
        with self.lock:
            self.events.append((self.clock(), tokens))


class CircuitBreaker:
    """After `failures` failures within `window_s` a provider is skipped for `cooldown_s`."""

    def __init__(
        self, failures: int, window_s: float, cooldown_s: float, clock: Callable[[], float]
    ) -> None:
        self.n, self.window, self.cooldown, self.clock = failures, window_s, cooldown_s, clock
        self.times: list[float] = []
        self.open_until = 0.0
        self.lock = threading.Lock()

    def allow(self) -> bool:
        with self.lock:
            return self.clock() >= self.open_until

    def failure(self) -> None:
        with self.lock:
            now = self.clock()
            self.times = [t for t in self.times if now - t <= self.window] + [now]
            if len(self.times) >= self.n:
                self.open_until = now + self.cooldown
                self.times = []

    def success(self) -> None:
        with self.lock:
            self.times = []

    @property
    def degraded(self) -> bool:
        return not self.allow()


@dataclass
class ChainEntry:
    alias: str
    provider_id: str
    model: str
    skip: str | None = None  # why this entry is not usable right now


class NoProviderAvailable(Exception):
    pass


class LLMRouter:
    def __init__(
        self,
        cfg: LlmCfg,
        registry: ProviderRegistry,
        usage: UsageTracker,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 2,
        seed: int = 0,
    ) -> None:
        self.cfg, self.reg, self.usage = cfg, registry, usage
        self.clock, self.sleep, self.max_retries = clock, sleep, max_retries
        self.rng = random.Random(seed)
        b = cfg.circuit_breaker
        self.breakers = {
            p: CircuitBreaker(b.failures, b.window_s, b.cooldown_s, clock)
            for p in registry.providers
        }
        self.buckets: dict[str, TokenBucket] = {}
        self.windows: dict[str, TokenWindow] = {}
        for pid, lim in cfg.limits.items():
            if "rpm" in lim:
                self.buckets[pid] = TokenBucket(lim["rpm"], clock, sleep)
            if "tpm" in lim:
                self.windows[pid] = TokenWindow(lim["tpm"], clock, sleep)
        self._lock = threading.Lock()

    # ---- resolution -----------------------------------------------------------------------
    def alias_for(self, agent: str) -> str:
        return self.cfg.agents.get(agent) or DEFAULT_ALIAS.get(agent, "fast")

    def chain(self, agent: str) -> list[ChainEntry]:
        target = self.alias_for(agent)
        if "/" in target:  # a single provider/model override
            refs, alias = [target], "direct"
        else:
            refs, alias = self.cfg.aliases.get(target, []), target
        entries = [self._entry(alias, r) for r in refs]
        if alias != "direct" and not any(e.skip is None for e in entries):
            entries += self._auto_entries(alias)  # nothing usable configured: pick from the keys
        return entries

    def _auto_entries(self, alias: str) -> list[ChainEntry]:
        out = []
        for pid, p in self.reg.providers.items():
            keyed = bool(p.key_env and self.reg.env.get(p.key_env))
            if not keyed or p.local or p.status != "ready" or self.cfg.local_only:
                continue  # only a provider whose key is set: a keyless endpoint may be unreachable
            if self.cfg.allowed_providers and pid not in self.cfg.allowed_providers:
                continue
            model = self.reg.auto_model(pid, "fast" if alias == "fast" else "strong")
            if model:
                out.append(self._entry(alias, f"{pid}/{model}"))
        return out

    def _entry(self, alias: str, ref: str) -> ChainEntry:
        pid, _, model = ref.partition("/")
        e = ChainEntry(alias, pid, model)
        p = self.reg.providers.get(pid)
        if p is None:
            e.skip = "provider not configured"
        elif not model or "<" in model:
            e.skip = "model not set (placeholder)"
        elif self.cfg.local_only and not p.local:
            e.skip = "blocked by local_only"
        elif self.cfg.allowed_providers and pid not in self.cfg.allowed_providers and not p.local:
            e.skip = "not in allowed_providers"
        elif p.status != "ready":
            e.skip = f"no key ({p.key_env})"
        elif not self.breakers[pid].allow():
            e.skip = "circuit open (degraded)"
        elif self._rpd_reached(pid):
            e.skip = "daily request cap reached"
        elif not p.local and p.protocol != "demo" and self.usage.monthly_capped():
            e.skip = "monthly cap reached"
        return e

    def _rpd_reached(self, pid: str) -> bool:
        rpd = self.cfg.limits.get(pid, {}).get("rpd")
        return rpd is not None and self.usage.calls_today(pid) >= rpd

    def route_table(self, agents: list[str]) -> list[dict[str, Any]]:
        """`yth llm route`: how each agent resolves right now, skipped entries included."""
        out = []
        for a in agents:
            ch = self.chain(a)
            use = next((e for e in ch if e.skip is None), None)
            out.append({
                "agent": a, "alias": self.alias_for(a),
                "uses": f"{use.provider_id}/{use.model}" if use else "template",
                "chain": [{"ref": f"{e.provider_id}/{e.model}", "skip": e.skip} for e in ch],
            })  # fmt: skip
        return out

    # ---- calling ----------------------------------------------------------------------------
    def call(
        self, agent: str, out_model: type[BaseModel], req: LLMRequest, *, prompt_version: str = ""
    ) -> tuple[BaseModel, StepRecord]:
        step = StepRecord(agent=agent, alias=self.alias_for(agent), prompt_version=prompt_version)
        req.temperature = self.cfg.temperature
        first_failed: str | None = None
        for e in self.chain(agent):
            if e.skip is not None:
                continue
            p = self.reg.providers[e.provider_id]
            try:
                value = self._call_entry(p, e, out_model, req, step)
            except LLMError as err:
                step.error_class = err.kind
                if first_failed is None:
                    first_failed = f"{e.provider_id}/{e.model}"
                continue
            step.fallback_from = first_failed
            step.status = "fallback" if first_failed else "ok"
            if first_failed is None:
                step.error_class = None
            return value, step
        # chain exhausted or empty: the agent's template, which never fails
        from yourtradinghelp.agents.templates import respond

        step.fallback_from = first_failed
        step.status = "template"
        step.provider_id, step.protocol, step.model_requested = "demo", "demo", "template"
        step.model_returned, step.structured_mode, step.attempts = "template", "template", 0
        return out_model.model_validate(respond(req)), step

    def _call_entry(
        self,
        p: Provider,
        e: ChainEntry,
        out_model: type[BaseModel],
        req: LLMRequest,
        step: StepRecord,
    ) -> BaseModel:
        caps = p.capabilities(e.model)
        br = self.breakers[p.id]
        est = (len(req.system) + len(req.user)) // 4 + req.max_tokens
        attempts = 0
        while True:
            if (b := self.buckets.get(p.id)) is not None:
                b.acquire()
            if (w := self.windows.get(p.id)) is not None:
                w.wait_for(est)
            attempts += 1
            try:
                r = structured_call(p.adapter, e.model, caps, req, out_model)
            except LLMError as err:
                if err.kind not in NOT_COUNTED:
                    br.failure()
                if err.kind not in ("capped", "no_key", "blocked"):
                    self.usage.count_call(p.id, e.model)
                if err.kind in RETRYABLE and attempts <= self.max_retries and br.allow():
                    delay = err.retry_after
                    if delay is None:
                        delay = min(2.0**attempts, 30.0) * (0.5 + self.rng.random() / 2)
                    self.sleep(delay)
                    continue
                raise
            br.success()
            self.usage.count_call(p.id, e.model, r.attempts)
            if (w := self.windows.get(p.id)) is not None:
                w.add(r.input_tokens + r.output_tokens)
            step.provider_id, step.protocol = p.id, p.protocol
            step.model_requested, step.model_returned = e.model, r.model_returned or e.model
            step.structured_mode, step.attempts = (
                r.mode,
                step.attempts + attempts + (r.attempts - 1),
            )
            step.input_tokens, step.output_tokens, step.cached_tokens = (
                r.input_tokens,
                r.output_tokens,
                r.cached_tokens,
            )
            step.latency_ms = r.latency_ms
            step.cost = call_cost(caps, r.input_tokens, r.output_tokens, r.cached_tokens)
            return r.value

    # ---- provider test --------------------------------------------------------------------------
    def probe(self, provider_id: str, model: str) -> dict[str, Any]:
        """Settings -> Test: auth, latency and one structured-output probe."""

        class Probe(BaseModel):
            ok: bool

        p = self.reg.get(provider_id)
        if p.status != "ready":
            return {"ok": False, "error": f"no key ({p.key_env})"}
        req = LLMRequest(
            system="Reply with JSON.",
            user="AGENT: probe\nCONTEXT_JSON:\n{}",
            max_tokens=32,
            meta={"agent": "probe"},
        )
        t0 = time.monotonic()
        try:
            r = structured_call(p.adapter, model, p.capabilities(model), req, Probe)
        except LLMError as e:
            return {"ok": False, "error": e.kind, "detail": str(e)}
        return {
            "ok": bool(getattr(r.value, "ok", False)), "mode": r.mode, "model_returned": r.model_returned,
            "latency_ms": int((time.monotonic() - t0) * 1000),
        }  # fmt: skip
