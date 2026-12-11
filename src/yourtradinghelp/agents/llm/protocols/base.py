"""Adapter base: one `complete` call per protocol, errors mapped to `LLMError` kinds."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from yourtradinghelp.agents.llm.types import (
    HttpResponse,
    LLMError,
    LLMRequest,
    ModelInfo,
    RawResponse,
    StructuredMode,
    Transport,
)


def schema_hint(req: LLMRequest) -> str:
    """Schema text added to the prompt for json_mode and plain (spec 6.8.6 cascade 3 and 4)."""
    if not req.schema:
        return req.user
    return (
        f"{req.user}\n\nReturn only a JSON object that matches this JSON schema, with no other "
        f"text:\n{json.dumps(req.schema, sort_keys=True)}"
    )


def retry_after(resp: HttpResponse) -> float | None:
    for k, v in resp.headers.items():
        if k.lower() == "retry-after":
            try:
                return max(0.0, float(v))
            except ValueError:
                return None
    return None


def raise_for_status(resp: HttpResponse) -> None:
    s = resp.status
    if 200 <= s < 300:
        return
    detail = (resp.text or "")[:200]
    if s == 429:
        raise LLMError("rate_limit", detail, retry_after=retry_after(resp))
    if s >= 500:
        raise LLMError("server", f"HTTP {s} {detail}")
    if s in (401, 403):
        raise LLMError("auth", f"HTTP {s}")
    low = detail.lower()
    if s in (400, 404, 422) and any(
        w in low for w in ("response_format", "json_schema", "tool", "not support", "unsupported")
    ):
        raise LLMError("unsupported_mode", f"HTTP {s} {detail}")
    raise LLMError("client", f"HTTP {s} {detail}")


class Adapter(ABC):
    protocol: str = ""

    def __init__(
        self,
        transport: Transport,
        *,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 30.0,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.transport = transport
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.extra_headers = dict(extra_headers or {})

    @abstractmethod
    def complete(self, model: str, req: LLMRequest, mode: StructuredMode) -> RawResponse: ...

    @abstractmethod
    def list_models(self) -> list[ModelInfo]: ...

    def _post(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> Any:
        try:
            resp = self.transport.post(url, {**self.extra_headers, **headers}, body, self.timeout)
        except TimeoutError as e:
            raise LLMError("timeout", str(e)) from e
        raise_for_status(resp)
        if resp.body is None:
            raise LLMError("empty", "response body is not JSON")
        return resp.body

    def _get(self, url: str, headers: dict[str, str]) -> Any:
        try:
            resp = self.transport.get(url, {**self.extra_headers, **headers}, self.timeout)
        except TimeoutError as e:
            raise LLMError("timeout", str(e)) from e
        raise_for_status(resp)
        return resp.body
