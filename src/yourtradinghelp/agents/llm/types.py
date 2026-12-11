"""Shared types of the model-agnostic LLM layer (spec 6.8.6).

Agents never name a vendor: they build an `LLMRequest` and the router turns an alias into a
provider, a model and a protocol adapter. Adapters talk to the network only through a
`Transport`, so every adapter is tested against a fake with no socket.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

StructuredMode = Literal["json_schema", "tool_call", "json_mode", "plain"]
MODE_ORDER: tuple[StructuredMode, ...] = ("json_schema", "tool_call", "json_mode", "plain")


class LLMError(Exception):
    """A provider failure with a class the router acts on.

    kinds: rate_limit, server, timeout, auth, client, unsupported_mode, refusal, empty, schema,
    capped, blocked, no_key.
    """

    def __init__(self, kind: str, message: str = "", *, retry_after: float | None = None) -> None:
        super().__init__(f"{kind}: {message}" if message else kind)
        self.kind = kind
        self.retry_after = retry_after


RETRYABLE = {"rate_limit", "server", "timeout"}
FALLBACK_KINDS = RETRYABLE | {"refusal", "empty", "schema", "capped", "auth", "client", "no_key"}


@dataclass
class LLMRequest:
    system: str
    user: str
    schema: dict[str, Any] | None = None  # JSON schema of the expected output
    schema_name: str = "output"
    max_tokens: int = 1024
    temperature: float = 0.0
    seed: int | None = 0
    meta: dict[str, Any] = field(default_factory=dict)  # only the demo provider reads `meta`


@dataclass
class RawResponse:
    text: str | None = None  # message text (JSON text in json modes)
    args: Any = None  # forced tool call arguments, already parsed
    model_returned: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    refusal: bool = False


@dataclass(frozen=True)
class Capabilities:
    """What a `provider/model` supports (spec 6.8.6 Capabilities)."""

    structured: tuple[StructuredMode, ...] = ("json_mode",)
    tools: bool = True
    context_window: int = 32_000
    max_output: int = 4096
    streaming: bool = True
    seed: bool = False
    price_in: float = 0.0  # USD per million input tokens
    price_out: float = 0.0


@dataclass
class ModelInfo:
    id: str
    context_window: int | None = None
    price_in: float | None = None
    price_out: float | None = None


@dataclass
class HttpResponse:
    status: int
    body: Any = None  # parsed JSON, or None when the body is not JSON
    headers: dict[str, str] = field(default_factory=dict)
    text: str = ""


class Transport(Protocol):
    def post(
        self, url: str, headers: dict[str, str], body: dict[str, Any], timeout: float
    ) -> HttpResponse: ...

    def get(self, url: str, headers: dict[str, str], timeout: float) -> HttpResponse: ...


class UrllibTransport:
    """Standard-library HTTP. Never used by tests or the demo (they inject a fake)."""

    def _do(self, req: urllib.request.Request, timeout: float) -> HttpResponse:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
                raw = r.read().decode("utf-8", "replace")
                return HttpResponse(r.status, _maybe_json(raw), dict(r.headers.items()), raw)
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", "replace")
            return HttpResponse(e.code, _maybe_json(raw), dict(e.headers.items()), raw)
        except TimeoutError as e:
            raise TimeoutError(str(e)) from e
        except urllib.error.URLError as e:
            if isinstance(e.reason, TimeoutError):
                raise TimeoutError(str(e)) from e
            raise LLMError("server", f"connection failed: {e.reason}") from e

    def post(
        self, url: str, headers: dict[str, str], body: dict[str, Any], timeout: float
    ) -> HttpResponse:
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(  # noqa: S310
            url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST"
        )
        return self._do(req, timeout)

    def get(self, url: str, headers: dict[str, str], timeout: float) -> HttpResponse:
        return self._do(urllib.request.Request(url, headers=headers, method="GET"), timeout)  # noqa: S310


def _maybe_json(raw: str) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        return None
