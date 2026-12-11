"""`demo`: the built-in template provider (spec 6.8.6). Offline and deterministic.

It never reads a network or a key. The agent layer hands it a `responder` that fills the agent's
template from the context slice carried in `req.meta`; the cascade then validates the result like
any other model's reply.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from yourtradinghelp.agents.llm.types import LLMRequest, ModelInfo, RawResponse, StructuredMode

Responder = Callable[[LLMRequest], dict[str, Any]]


class DemoAdapter:
    protocol = "demo"

    def __init__(self, responder: Responder | None = None) -> None:
        self._responder = responder

    @property
    def responder(self) -> Responder:
        if self._responder is None:
            from yourtradinghelp.agents.templates import (
                respond,  # local import: agents depend on llm
            )

            self._responder = respond
        return self._responder

    def complete(self, model: str, req: LLMRequest, mode: StructuredMode) -> RawResponse:
        out = self.responder(req)
        text = json.dumps(out, sort_keys=True)
        return RawResponse(
            text=text, model_returned="demo-template-1",
            input_tokens=(len(req.system) + len(req.user)) // 4, output_tokens=len(text) // 4,
        )  # fmt: skip

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(id="template", context_window=1_000_000, price_in=0.0, price_out=0.0)]
