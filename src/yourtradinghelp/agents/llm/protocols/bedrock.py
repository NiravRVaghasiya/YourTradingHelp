"""AWS Bedrock Converse API. The AWS client is injected; `boto3` is imported only when none is
given, so the package needs no AWS dependency and tests use a fake client."""

from __future__ import annotations

from typing import Any

from yourtradinghelp.agents.llm.protocols.base import schema_hint
from yourtradinghelp.agents.llm.types import (
    LLMError,
    LLMRequest,
    ModelInfo,
    RawResponse,
    StructuredMode,
)


class BedrockAdapter:
    protocol = "bedrock"

    def __init__(
        self, client: Any = None, *, region: str | None = None, profile: str | None = None
    ) -> None:
        self._client = client
        self.region, self.profile = region, profile

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                import boto3  # type: ignore[import-not-found,unused-ignore]
            except ImportError as e:
                raise LLMError("no_key", "bedrock needs boto3 (pip install boto3)") from e
            session = boto3.Session(profile_name=self.profile, region_name=self.region)
            self._client = session.client("bedrock-runtime")
        return self._client

    def build_args(self, model: str, req: LLMRequest, mode: StructuredMode) -> dict[str, Any]:
        user = req.user if mode == "tool_call" else schema_hint(req)
        args: dict[str, Any] = {
            "modelId": model,
            "system": [{"text": req.system}],
            "messages": [{"role": "user", "content": [{"text": user}]}],
            "inferenceConfig": {"temperature": req.temperature, "maxTokens": req.max_tokens},
        }
        if req.schema and mode == "tool_call":
            args["toolConfig"] = {
                "tools": [
                    {
                        "toolSpec": {
                            "name": req.schema_name,
                            "description": "Return the result.",
                            "inputSchema": {"json": req.schema},
                        }
                    }
                ],
                "toolChoice": {"tool": {"name": req.schema_name}},
            }
        return args

    def complete(self, model: str, req: LLMRequest, mode: StructuredMode) -> RawResponse:
        try:
            data = self.client.converse(**self.build_args(model, req, mode))
        except LLMError:
            raise
        except TimeoutError as e:
            raise LLMError("timeout", str(e)) from e
        except Exception as e:  # botocore ClientError and friends, matched by error code
            code = str(getattr(e, "response", {}).get("Error", {}).get("Code", type(e).__name__))
            if "Throttling" in code or "TooManyRequests" in code:
                raise LLMError("rate_limit", code) from e
            if "Timeout" in code:
                raise LLMError("timeout", code) from e
            if "AccessDenied" in code or "Unrecognized" in code:
                raise LLMError("auth", code) from e
            if "Validation" in code:
                raise LLMError("unsupported_mode", code) from e
            raise LLMError("server", code) from e
        usage = data.get("usage") or {}
        out = RawResponse(
            model_returned=model,
            input_tokens=int(usage.get("inputTokens", 0)),
            output_tokens=int(usage.get("outputTokens", 0)),
            cached_tokens=int(usage.get("cacheReadInputTokens", 0)),
        )
        if data.get("stopReason") in ("guardrail_intervened", "content_filtered"):
            out.refusal = True
            return out
        texts = []
        for block in ((data.get("output") or {}).get("message") or {}).get("content", []):
            if "toolUse" in block:
                out.args = block["toolUse"].get("input")
                return out
            if "text" in block:
                texts.append(str(block["text"]))
        out.text = "".join(texts) or None
        return out

    def list_models(self) -> list[ModelInfo]:
        try:
            client = self.client
            data = (
                client.list_foundation_models() if hasattr(client, "list_foundation_models") else {}
            )
        except LLMError:
            raise
        return [ModelInfo(id=str(m["modelId"])) for m in data.get("modelSummaries", [])]
