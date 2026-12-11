"""Google Gemini `generateContent` (AI Studio): `responseSchema` for native structured output."""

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

_DROP = {"additionalProperties", "title", "$defs", "default"}


def gemini_schema(schema: Any, defs: dict[str, Any] | None = None) -> Any:
    """Gemini accepts an OpenAPI subset: inline `$ref`s and drop unsupported keywords."""
    if defs is None and isinstance(schema, dict):
        defs = schema.get("$defs", {})
    if isinstance(schema, dict):
        if "$ref" in schema:
            name = str(schema["$ref"]).rsplit("/", 1)[-1]
            return gemini_schema((defs or {}).get(name, {}), defs)
        return {k: gemini_schema(v, defs) for k, v in schema.items() if k not in _DROP}
    if isinstance(schema, list):
        return [gemini_schema(v, defs) for v in schema]
    return schema


class GeminiAdapter(Adapter):
    protocol = "gemini"

    def __init__(self, *args: Any, **kw: Any) -> None:
        if not args and "base_url" not in kw:
            kw["base_url"] = "https://generativelanguage.googleapis.com"
        super().__init__(*args, **kw)

    def _headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.api_key} if self.api_key else {}

    def build_body(self, model: str, req: LLMRequest, mode: StructuredMode) -> dict[str, Any]:
        user = req.user if mode == "json_schema" else schema_hint(req)
        cfg: dict[str, Any] = {"temperature": req.temperature, "maxOutputTokens": req.max_tokens}
        if req.seed is not None:
            cfg["seed"] = req.seed
        if req.schema and mode == "json_schema":
            cfg["responseMimeType"] = "application/json"
            cfg["responseSchema"] = gemini_schema(req.schema)
        elif mode == "json_mode":
            cfg["responseMimeType"] = "application/json"
        return {
            "systemInstruction": {"parts": [{"text": req.system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": cfg,
        }

    def complete(self, model: str, req: LLMRequest, mode: StructuredMode) -> RawResponse:
        data = self._post(
            f"{self.base_url}/v1beta/models/{model}:generateContent",
            self._headers(),
            self.build_body(model, req, mode),
        )
        u = data.get("usageMetadata") or {}
        out = RawResponse(
            model_returned=str(data.get("modelVersion", model)),
            input_tokens=int(u.get("promptTokenCount", 0)),
            output_tokens=int(u.get("candidatesTokenCount", 0)),
            cached_tokens=int(u.get("cachedContentTokenCount", 0)),
        )
        if (data.get("promptFeedback") or {}).get("blockReason"):
            out.refusal = True
            return out
        cands = data.get("candidates") or []
        if not cands:
            raise LLMError("empty", "no candidates")
        if cands[0].get("finishReason") in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT"):
            out.refusal = True
            return out
        parts = (cands[0].get("content") or {}).get("parts") or []
        out.text = "".join(str(p.get("text", "")) for p in parts) or None
        return out

    def list_models(self) -> list[ModelInfo]:
        data = self._get(f"{self.base_url}/v1beta/models", self._headers()) or {}
        return [
            ModelInfo(
                id=str(m["name"]).removeprefix("models/"),
                context_window=m.get("inputTokenLimit"),
            )
            for m in data.get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", ["generateContent"])
        ]
