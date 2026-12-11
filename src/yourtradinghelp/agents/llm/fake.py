"""Fake provider servers for tests, evals and the offline demo: no socket is ever opened.

`FakeTransport` stands in for HTTP. `oracle_handler` answers any of the OpenAI, Anthropic and
Gemini wire formats with the agent's template (so the real adapters, cascade, router and guard
run end to end). `Faults` scripts failures: 429, 5xx, timeout, malformed JSON, refusal, empty.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from typing import Any

from yourtradinghelp.agents.llm.types import HttpResponse
from yourtradinghelp.agents.prompts import parse_user
from yourtradinghelp.agents.templates import template_output

Handler = Callable[[str, dict[str, str], dict[str, Any] | None], HttpResponse]


class FakeTransport:
    def __init__(self, handler: Handler | None = None) -> None:
        self.handler = handler or oracle_handler
        self.calls: list[tuple[str, str, dict[str, str], dict[str, Any] | None]] = []
        self._lock = threading.Lock()

    def _go(
        self, verb: str, url: str, headers: dict[str, str], body: dict[str, Any] | None
    ) -> HttpResponse:
        with self._lock:
            self.calls.append((verb, url, headers, body))
        return self.handler(url, headers, body)

    def post(
        self, url: str, headers: dict[str, str], body: dict[str, Any], timeout: float
    ) -> HttpResponse:
        return self._go("POST", url, headers, body)

    def get(self, url: str, headers: dict[str, str], timeout: float) -> HttpResponse:
        return self._go("GET", url, headers, None)

    def urls(self) -> list[str]:
        return [c[1] for c in self.calls if c[0] == "POST"]


def _user_text(url: str, body: dict[str, Any]) -> str:
    if "/chat/completions" in url:
        return str(body["messages"][-1]["content"])
    if "/v1/messages" in url:
        return str(body["messages"][0]["content"])
    if ":generateContent" in url:
        return str(body["contents"][0]["parts"][0]["text"])
    raise ValueError(f"unknown endpoint {url}")


def wrap(
    url: str, body: dict[str, Any], payload: dict[str, Any], model: str = "fake-model"
) -> HttpResponse:
    """A success response in the wire format of the endpoint, honouring the structured mode asked."""
    text = json.dumps(payload)
    usage_in, usage_out = len(json.dumps(body)) // 4, len(text) // 4
    if "/chat/completions" in url:
        msg: dict[str, Any] = {"role": "assistant", "content": text}
        if body.get("tools"):
            name = body["tools"][0]["function"]["name"]
            msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": name, "arguments": text}}
                ],
            }
        data = {"model": model, "choices": [{"message": msg, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": usage_in, "completion_tokens": usage_out}}  # fmt: skip
    elif "/v1/messages" in url:
        blocks: list[dict[str, Any]] = [{"type": "text", "text": text}]
        if body.get("tools"):
            blocks = [
                {"type": "tool_use", "id": "t1", "name": body["tools"][0]["name"], "input": payload}
            ]
        data = {"model": model, "content": blocks, "stop_reason": "end_turn",
                "usage": {"input_tokens": usage_in, "output_tokens": usage_out}}  # fmt: skip
    else:
        data = {"modelVersion": model, "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": usage_in, "candidatesTokenCount": usage_out}}  # fmt: skip
    return HttpResponse(200, data, {}, json.dumps(data))


def models_response(url: str) -> HttpResponse:
    if "generativelanguage" in url or "/v1beta/models" in url:
        data: dict[str, Any] = {
            "models": [
                {
                    "name": "models/fake-flash",
                    "inputTokenLimit": 1_000_000,
                    "supportedGenerationMethods": ["generateContent"],
                }
            ]
        }
    else:
        data = {
            "data": [
                {
                    "id": "fake-small",
                    "context_length": 32000,
                    "pricing": {"prompt": "0.0000002", "completion": "0.0000006"},
                },
                {"id": "fake-large"},
            ]
        }
    return HttpResponse(200, data, {}, json.dumps(data))


def oracle_handler(url: str, headers: dict[str, str], body: dict[str, Any] | None) -> HttpResponse:
    if body is None:
        return models_response(url)
    agent, ctx, fb = parse_user(_user_text(url, body))
    payload = {"ok": True} if agent == "probe" else template_output(agent, ctx, fb)
    return wrap(url, body, payload)


class Faults:
    """Wraps a handler and applies scripted faults, in order, to the calls that match `host`."""

    def __init__(self, inner: Handler | None = None) -> None:
        self.inner = inner or oracle_handler
        self.plans: dict[str, list[str]] = {}
        self.seen: dict[str, int] = {}
        self._lock = threading.Lock()

    def script(self, host: str, *faults: str) -> Faults:
        self.plans[host] = list(faults)
        return self

    def __call__(
        self, url: str, headers: dict[str, str], body: dict[str, Any] | None
    ) -> HttpResponse:
        with self._lock:
            host = next((h for h in self.plans if h in url), None)
            self.seen[host or ""] = self.seen.get(host or "", 0) + 1
            fault = self.plans[host].pop(0) if host and self.plans[host] else "ok"
        if fault == "ok" or body is None:
            return self.inner(url, headers, body)
        if fault == "429":
            return HttpResponse(
                429, {"error": "rate limited"}, {"Retry-After": "1"}, "rate limited"
            )
        if fault == "500":
            return HttpResponse(503, None, {}, "service unavailable")
        if fault == "timeout":
            raise TimeoutError("fake timeout")
        if fault == "malformed":
            return wrap(url, body, {"unexpected": 1})
        if fault == "garbage":
            r = wrap(url, body, {})
            return _with_text(url, r, "this is not json {")
        if fault == "empty":
            return _with_text(url, wrap(url, body, {}), "")
        if fault == "refusal":
            if "/chat/completions" in url:
                data = {
                    "model": "m",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "refusal": "I cannot help",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {},
                }
            elif "/v1/messages" in url:
                data = {"model": "m", "content": [], "stop_reason": "refusal", "usage": {}}
            else:
                data = {"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {}}
            return HttpResponse(200, data, {}, json.dumps(data))
        if fault == "unsupported":
            return HttpResponse(
                400,
                {"error": "response_format json_schema is not supported"},
                {},
                "response_format json_schema is not supported",
            )
        if fault == "401":
            return HttpResponse(401, {"error": "bad key"}, {}, "bad key")
        raise ValueError(f"unknown fault {fault}")


def _with_text(url: str, r: HttpResponse, text: str) -> HttpResponse:
    data = r.body
    if "/chat/completions" in url:
        data["choices"][0]["message"] = {"role": "assistant", "content": text}
    elif "/v1/messages" in url:
        data["content"] = [{"type": "text", "text": text}]
    else:
        data["candidates"][0]["content"]["parts"] = [{"text": text}]
    return HttpResponse(200, data, {}, json.dumps(data))
