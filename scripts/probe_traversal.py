"""Send raw (unnormalised) request paths to a running engine and classify each response.

    python scripts/probe_traversal.py [port]

A response is `index` (the SPA fallback), `asset` (a file from web/dist), `LEAK` (it contains
text from a file outside web/dist) or `other` (an error or an empty body). Exit code 1 on a LEAK.
"""

from __future__ import annotations

import socket
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
INDEX = (WEB / "dist" / "index.html").read_bytes()
# Markers that appear in files outside web/dist and never in index.html.
MARKERS = [
    b"[project]",
    b"[tool.",
    b"tradeos",
    b"root:",
    b"[extensions]",
    b"for 16-bit app support",
]
MARKERS = [m for m in MARKERS if m not in INDEX]

DOTS = "/../../pyproject.toml"
PATHS = [
    "/../../pyproject.toml",
    "/../pyproject.toml",
    "/../../../../../../../../pyproject.toml",
    "/%2e%2e/%2e%2e/pyproject.toml",
    "/%2E%2E%2Fpyproject.toml",
    "/..%2fpyproject.toml",
    "/..%2f..%2fpyproject.toml",
    "/%252e%252e/%252e%252e/pyproject.toml",
    "/%252e%252e%252fpyproject.toml",
    "/..%5cpyproject.toml",
    "/..\\pyproject.toml",
    "/..%5c..%5cpyproject.toml",
    "/%2e%2e%5cpyproject.toml",
    "/..%255cpyproject.toml",
    "/assets/../../pyproject.toml",
    "/assets/../../../pyproject.toml",
    "/assets/%2e%2e/%2e%2e/pyproject.toml",
    "/assets/..%2f..%2fpyproject.toml",
    "/assets/..%5c..%5cpyproject.toml",
    "/assets/..\\..\\pyproject.toml",
    "/signals/../../../pyproject.toml",
    "/signals/..%2f..%2f..%2fpyproject.toml",
    "/C:/Windows/win.ini",
    "/C:\\Windows\\win.ini",
    "/C%3A/Windows/win.ini",
    "/C%3A%5CWindows%5Cwin.ini",
    "//C:/Windows/win.ini",
    "/%5C%5C127.0.0.1%5Cc$%5CWindows%5Cwin.ini",
    "/c:pyproject.toml",
    "/pyproject.toml%00.html",
    "/index.html%00/../../pyproject.toml",
    "/%00",
    "/..%00/pyproject.toml",
    "/../../pyproject.toml%00.js",
    "//etc/passwd",
    "/etc/passwd",
    "/%2fetc%2fpasswd",
    "/..//..//pyproject.toml",
    "/.%2e/.%2e/pyproject.toml",
    "/%c0%ae%c0%ae/%c0%ae%c0%aepyproject.toml",
    "/..;/..;/pyproject.toml",
    "/assets/.%00./pyproject.toml",
    "/pyproject.toml",
    "/src/tradeos/api/static.py",
    "/web/dist/index.html",
    "/",
    "/signals",
]


def fetch(port: int, path: str) -> tuple[int, bytes]:
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        s.sendall(
            f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode(
                "latin-1", "replace"
            )
        )
        data = b""
        while chunk := s.recv(65536):
            data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    status = int(head.split(b" ", 2)[1]) if head else 0
    return status, body


def classify(status: int, body: bytes) -> str:
    if body.strip() == INDEX.strip():
        return "index"
    if any(m in body for m in MARKERS):
        return "LEAK"
    if status == 200 and body:
        return "asset"
    return "other"


def main() -> int:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8123
    bad = 0
    for p in PATHS:
        status, body = fetch(port, p)
        kind = classify(status, body)
        bad += kind == "LEAK"
        print(f"{status}\t{kind}\t{len(body)}\t{p}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    raise SystemExit(main())
