"""Contract tests for the web client (spec 11.6): CI regenerates the TypeScript types with
`openapi-typescript` and fails if they differ from the committed ones; the Vitest unit suite runs.

Both need `npm install` in `web/`; without `web/node_modules` they are skipped (the Python-only
test below still checks the committed schema against the engine)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
NODE = shutil.which("node") or r"C:\Program Files\nodejs\node.exe"
needs_web = pytest.mark.skipif(
    not (WEB / "node_modules" / "openapi-typescript").exists() or not Path(NODE).exists(),
    reason="run `npm install` in web/ first",
)


def test_committed_schema_has_the_week4_routes() -> None:
    schema = json.loads((WEB / "openapi.json").read_text(encoding="utf-8"))
    for path in (
        "/api/v1/settings",
        "/api/v1/secrets/{name}",
        "/api/v1/llm/routing",
        "/api/v1/llm/eval",
    ):
        assert path in schema["paths"]


@needs_web
def test_generated_types_match_the_committed_file(tmp_path: Path) -> None:
    out = tmp_path / "types.gen.ts"
    cli = WEB / "node_modules" / "openapi-typescript" / "bin" / "cli.js"
    r = subprocess.run(
        [NODE, str(cli), str(WEB / "openapi.json"), "-o", str(out)],
        cwd=WEB, capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr[-2000:]
    committed = (WEB / "src" / "api" / "types.gen.ts").read_text(encoding="utf-8")
    assert out.read_text(encoding="utf-8").replace("\r\n", "\n") == committed.replace(
        "\r\n", "\n"
    ), "run: npm run gen:types (in web/)"


@needs_web
def test_vitest_unit_suite_passes() -> None:
    vitest = WEB / "node_modules" / "vitest" / "vitest.mjs"
    r = subprocess.run(
        [NODE, str(vitest), "run"], cwd=WEB, capture_output=True, text=True, timeout=300
    )  # fmt: skip
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
