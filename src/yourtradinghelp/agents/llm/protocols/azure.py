"""Azure OpenAI / Azure AI Foundry: OpenAI bodies, per-deployment URLs, `api-key` header."""

from __future__ import annotations

from yourtradinghelp.agents.llm.protocols.base import Adapter
from yourtradinghelp.agents.llm.protocols.openai import OpenAIAdapter
from yourtradinghelp.agents.llm.types import ModelInfo, Transport


class AzureAdapter(OpenAIAdapter):
    protocol = "azure"

    def __init__(
        self,
        transport: Transport,
        *,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 30.0,
        extra_headers: dict[str, str] | None = None,
        api_version: str = "2024-10-21",
    ) -> None:
        Adapter.__init__(
            self, transport, base_url=base_url, api_key=api_key, timeout=timeout,
            extra_headers=extra_headers,
        )  # fmt: skip
        self.api_version = api_version

    def _url(self, model: str) -> str:
        # `model` is the deployment name
        return (
            f"{self.base_url}/openai/deployments/{model}/chat/completions"
            f"?api-version={self.api_version}"
        )

    def _headers(self) -> dict[str, str]:
        return {"api-key": self.api_key} if self.api_key else {}

    def list_models(self) -> list[ModelInfo]:
        data = (
            self._get(
                f"{self.base_url}/openai/models?api-version={self.api_version}", self._headers()
            )
            or {}
        )
        return [ModelInfo(id=str(m["id"])) for m in data.get("data", [])]
