"""Anthropic Messages API: forced tool call for structured output, prompt cache on the system."""

from __future__ import annotations

from typing import Any

from yourtradinghelp.agents.llm.protocols.base import Adapter, schema_hint
from yourtradinghelp.agents.llm.types import (
    LLMError,
    LLMRequest,
    ModelInfo,
    RawResponse,
    StructuredMode,
)


class AnthropicAdapter(Adapter):
    protocol = "anthropic"
    version = "2023-06-01"

    def _headers(self) -> dict[str, str]:
        h = {"anthropic-version": self.version}
        if self.api_key:
            h["x-api-key"] = self.api_key
        return h

    def build_body(self, model: str, req: LLMRequest, mode: StructuredMode) -> dict[str, Any]:
        user = req.user if mode == "tool_call" else schema_hint(req)
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            # the fixed system prompt comes first and is marked cacheable
            "system": [
                {"type": "text", "text": req.system, "cache_control": {"type": "ephemeral"}}
            ],
            "messages": [{"role": "user", "content": user}],
        }
        if req.schema and mode == "tool_call":
            body["tools"] = [
                {
                    "name": req.schema_name,
                    "description": "Return the result.",
                    "input_schema": req.schema,
                }
            ]
            body["tool_choice"] = {"type": "tool", "name": req.schema_name}
        return body

    def complete(self, model: str, req: LLMRequest, mode: StructuredMode) -> RawResponse:
        data = self._post(
            f"{self.base_url}/v1/messages", self._headers(), self.build_body(model, req, mode)
        )
        usage = data.get("usage") or {}
        out = RawResponse(
            model_returned=str(data.get("model", model)),
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            cached_tokens=int(usage.get("cache_read_input_tokens", 0)),
        )
        if data.get("stop_reason") == "refusal":
            out.refusal = True
            return out
        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise LLMError("empty", "no content blocks")
        texts = []
        for b in blocks:
            if b.get("type") == "tool_use":
                out.args = b.get("input")
                return out
            if b.get("type") == "text":
                texts.append(str(b.get("text", "")))
        out.text = "".join(texts) or None
        return out

    def list_models(self) -> list[ModelInfo]:
        data = self._get(f"{self.base_url}/v1/models", self._headers()) or {}
        return [ModelInfo(id=str(m["id"])) for m in data.get("data", [])]
