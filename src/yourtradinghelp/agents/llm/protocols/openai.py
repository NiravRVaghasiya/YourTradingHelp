"""OpenAI Chat Completions, used by OpenAI and every OpenAI-compatible endpoint (spec 6.8.6)."""

from __future__ import annotations

import json
from typing import Any

from yourtradinghelp.agents.llm.protocols.base import Adapter, schema_hint
from yourtradinghelp.agents.llm.types import (
    LLMError,
    LLMRequest,
    ModelInfo,
    RawResponse,
    StructuredMode,
)


class OpenAIAdapter(Adapter):
    protocol = "openai"

    def _url(self, model: str) -> str:
        return f"{self.base_url}/chat/completions"

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def build_body(self, model: str, req: LLMRequest, mode: StructuredMode) -> dict[str, Any]:
        user = req.user if mode in ("json_schema", "tool_call") else schema_hint(req)
        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": req.system},
                {"role": "user", "content": user},
            ],
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
        }
        if req.seed is not None:
            body["seed"] = req.seed
        if req.schema and mode == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": req.schema_name, "schema": req.schema, "strict": True},
            }
        elif req.schema and mode == "tool_call":
            body["tools"] = [
                {
                    "type": "function",
                    "function": {"name": req.schema_name, "parameters": req.schema},
                }
            ]
            body["tool_choice"] = {"type": "function", "function": {"name": req.schema_name}}
        elif mode == "json_mode":
            body["response_format"] = {"type": "json_object"}
        return body

    def complete(self, model: str, req: LLMRequest, mode: StructuredMode) -> RawResponse:
        data = self._post(self._url(model), self._headers(), self.build_body(model, req, mode))
        try:
            choice = data["choices"][0]
            msg = choice["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError("empty", "no choices in response") from e
        usage = data.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        out = RawResponse(
            model_returned=str(data.get("model", model)),
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            cached_tokens=int(details.get("cached_tokens", 0)),
        )
        if msg.get("refusal") or choice.get("finish_reason") == "content_filter":
            out.refusal = True
            return out
        calls = msg.get("tool_calls") or []
        if calls:
            raw = calls[0].get("function", {}).get("arguments", "")
            try:
                out.args = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                out.text = str(raw)  # malformed arguments: let the cascade repair it
            return out
        out.text = msg.get("content")
        return out

    def list_models(self) -> list[ModelInfo]:
        data = self._get(f"{self.base_url}/models", self._headers()) or {}
        out: list[ModelInfo] = []
        for m in data.get("data", []):
            price = m.get("pricing") or {}  # OpenRouter reports USD per token
            out.append(
                ModelInfo(
                    id=str(m["id"]),
                    context_window=m.get("context_length"),
                    price_in=_per_million(price.get("prompt")),
                    price_out=_per_million(price.get("completion")),
                )
            )
        return out


def _per_million(v: Any) -> float | None:
    try:
        return float(v) * 1e6
    except (TypeError, ValueError):
        return None
