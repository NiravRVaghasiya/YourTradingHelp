"""OpenAPI export. The app's TypeScript types are generated from this file (`openapi-typescript`,
Week 4); a CI contract test regenerates it and fails when it differs from the committed copy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from yourtradinghelp.api.main import create_app


def build_schema(data_dir: Path, config_path: Path) -> dict[str, Any]:
    # the schema does not need a running engine: no lifespan, so no database is opened
    return create_app(data_dir, config_path, write_cli_token=False).openapi()


def render(schema: dict[str, Any]) -> str:
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


def write_schema(out: Path, data_dir: Path, config_path: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(build_schema(data_dir, config_path)), encoding="utf-8", newline="\n")
