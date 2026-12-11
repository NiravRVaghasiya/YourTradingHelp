"""Serve the built web app from the engine (local and desktop mode, spec 8.2).

`/api`, `/health` and `/ws` are registered before this mount, so they always win. Any other GET
path returns `index.html` (client-side routing). When `web/dist` does not exist the engine
answers one explanatory page instead of a 404, so `yth ui` fails in a way a person can read.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, Response

MISSING_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>YourTradingHelp</title>
<body style="font-family:system-ui;max-width:42rem;margin:3rem auto;padding:0 1rem">
<h1>YourTradingHelp engine is running</h1>
<p>The web app has not been built: <code>web/dist</code> does not exist.</p>
<p>Build it with <code>npm install</code> and <code>npm run build</code> in the <code>web</code>
folder (needs Node.js with npm). The API is available under <code>/api/v1</code>; the schema is
in <code>web/openapi.json</code>.</p></body></html>"""


def mount_web(app: FastAPI, web_dir: Path) -> None:
    root = web_dir.resolve()
    index = root / "index.html"

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> Response:
        if path.startswith(("api/", "ws")) or path == "api":
            return Response(status_code=404)
        if not index.is_file():
            return HTMLResponse(MISSING_PAGE, status_code=503)
        if "\x00" in path:  # resolve() raises on a null byte: refuse it instead of a 500
            return Response(status_code=400)
        target = (root / path).resolve()
        if path and target.is_file() and target.is_relative_to(root):
            return FileResponse(target)
        return FileResponse(index)
