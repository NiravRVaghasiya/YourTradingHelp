"""Structured-output cascade (spec 6.8.6): schema in, validated Pydantic object out.

The best mode the model supports is tried first: native JSON schema, a forced tool call, JSON
mode with the schema in the prompt, then plain text. A provider that rejects a mode (HTTP
400 "unsupported") drops to the next one. A reply that does not validate gets ONE repair call
that returns the validation errors to the model; if that fails too the call raises
`LLMError("schema")` and the router moves to the next model in the chain.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from yourtradinghelp.agents.llm.types import (
    MODE_ORDER,
    Capabilities,
    LLMError,
    LLMRequest,
    RawResponse,
    StructuredMode,
)

T = TypeVar("T", bound=BaseModel)


class _Completer(Protocol):
    def complete(self, model: str, req: LLMRequest, mode: StructuredMode) -> RawResponse: ...


@dataclass
class StructuredResult:
    value: BaseModel
    mode: StructuredMode
    attempts: int
    model_returned: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    latency_ms: int


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


def parse_json_text(text: str) -> Any:
    """JSON from a reply, tolerating a code fence and text around one object."""
    t = _FENCE.sub("", text.strip())
    try:
        return json.loads(t)
    except ValueError:
        a, b = t.find("{"), t.rfind("}")
        if a >= 0 and b > a:
            return json.loads(t[a : b + 1])
        raise


def supported_modes(caps: Capabilities) -> list[StructuredMode]:
    modes = [m for m in MODE_ORDER if m in caps.structured and m != "plain"]
    return [*modes, "plain"]


def _payload(raw: RawResponse) -> Any:
    if raw.refusal:
        raise LLMError("refusal", "the model refused to answer")
    if raw.args is not None:
        return raw.args
    if not raw.text or not raw.text.strip():
        raise LLMError("empty", "empty reply")
    return parse_json_text(raw.text)


def structured_call(
    adapter: _Completer,
    model: str,
    caps: Capabilities,
    req: LLMRequest,
    out_model: type[T],
) -> StructuredResult:
    req = LLMRequest(
        system=req.system, user=req.user, schema=out_model.model_json_schema(),
        schema_name=out_model.__name__, max_tokens=min(req.max_tokens, caps.max_output),
        temperature=req.temperature, seed=req.seed if caps.seed else None, meta=req.meta,
    )  # fmt: skip
    t0 = time.monotonic()
    attempts = 0
    tokens = [0, 0, 0]
    last: LLMError | None = None
    for mode in supported_modes(caps):
        try:
            attempts += 1
            raw = adapter.complete(model, req, mode)
            tokens = [
                tokens[0] + raw.input_tokens,
                tokens[1] + raw.output_tokens,
                tokens[2] + raw.cached_tokens,
            ]
            try:
                value = out_model.model_validate(_payload(raw))
            except (ValidationError, ValueError) as err:
                # one repair call in the same mode, with the errors returned to the model
                attempts += 1
                repair = LLMRequest(
                    system=req.system,
                    user=req.user + "\n\nYour previous reply was invalid: "
                    + str(err)[:600] + "\nReturn a corrected JSON object only.",
                    schema=req.schema, schema_name=req.schema_name, max_tokens=req.max_tokens,
                    temperature=req.temperature, seed=req.seed, meta={**req.meta, "repair": True},
                )  # fmt: skip
                raw = adapter.complete(model, repair, mode)
                tokens = [
                    tokens[0] + raw.input_tokens,
                    tokens[1] + raw.output_tokens,
                    tokens[2] + raw.cached_tokens,
                ]
                try:
                    value = out_model.model_validate(_payload(raw))
                except (ValidationError, ValueError) as err2:
                    raise LLMError("schema", f"invalid after repair: {str(err2)[:200]}") from err2
            return StructuredResult(
                value, mode, attempts, raw.model_returned, tokens[0], tokens[1], tokens[2],
                int((time.monotonic() - t0) * 1000),
            )  # fmt: skip
        except LLMError as e:
            if e.kind == "unsupported_mode":
                last = e
                continue
            raise
    raise last or LLMError("schema", "no usable structured mode")
