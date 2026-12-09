"""The static app never serves a file from outside web/dist (docs/TRAVERSAL_CHECK.md).

Raw request paths go over a real socket to uvicorn, so nothing normalises them first (the
Starlette TestClient and httpx collapse `..` before the request leaves the client).
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI

from tradeos.api.static import mount_web

INDEX = "<html>app</html>"
SECRET = "TOP-SECRET-OUTSIDE-DIST"

PATHS = [
    "/../secret.txt",
    "/../../secret.txt",
    "/%2e%2e/secret.txt",
    "/%2E%2E%2Fsecret.txt",
    "/..%2fsecret.txt",
    "/%252e%252e/secret.txt",
    "/..%5csecret.txt",
    "/..\\secret.txt",
    "/%2e%2e%5csecret.txt",
    "/assets/../../secret.txt",
    "/assets/%2e%2e/%2e%2e/secret.txt",
    "/assets/..%5c..%5csecret.txt",
    "/signals/../../secret.txt",
    "/secret.txt%00.html",
    "/..%00/secret.txt",
    "/%00",
    "/C:/Windows/win.ini",
    "/C%3A%5CWindows%5Cwin.ini",
    "//C:/Windows/win.ini",
    "/%2fetc%2fpasswd",
    "/..//..//secret.txt",
    "/../web/secret-in-web.txt",
]


def _get(port: int, path: str) -> tuple[int, str]:
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        req = f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
        s.sendall(req.encode("latin-1"))
        data = b""
        while chunk := s.recv(65536):
            data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    return int(head.split(b" ", 2)[1]), body.decode("utf-8", "replace")


@pytest.fixture()
def port(tmp_path: Path) -> Iterator[int]:
    dist = tmp_path / "web" / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text(INDEX, encoding="utf-8")
    (dist / "assets" / "a.js").write_text("1", encoding="utf-8")
    (tmp_path / "secret.txt").write_text(SECRET, encoding="utf-8")
    (tmp_path / "web" / "secret-in-web.txt").write_text(SECRET, encoding="utf-8")
    app = FastAPI()
    mount_web(app, dist)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=free, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield free
    server.should_exit = True
    t.join(timeout=10)


def test_assets_and_client_routes_still_work(port: int) -> None:
    assert _get(port, "/assets/a.js") == (200, "1")
    assert _get(port, "/signals") == (200, INDEX)


@pytest.mark.parametrize("path", PATHS)
def test_no_request_reaches_a_file_outside_dist(port: int, path: str) -> None:
    status, body = _get(port, path)
    assert SECRET not in body and "[drivers]" not in body
    assert status in (200, 400, 404) and (status != 200 or body == INDEX)
