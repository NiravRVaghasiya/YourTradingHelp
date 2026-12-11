"""Writes src-tauri/app-icon.png (1024 px placeholder: rising bars on a dark tile), stdlib only.
Regenerate the icon set with: web/node_modules/.bin/tauri icon src-tauri/app-icon.png"""

import struct
import sys
import zlib
from pathlib import Path

N, R = 1024, 180  # size, corner radius
BG, FG = (15, 23, 42, 255), (34, 197, 94, 255)
BARS = [(232, 600), (402, 470), (572, 330), (742, 200)]  # (left x, top y); bottom at 820, width 110


def pixel(x: int, y: int) -> tuple[int, int, int, int]:
    cx, cy = min(max(x, R), N - 1 - R), min(max(y, R), N - 1 - R)
    if (x - cx) ** 2 + (y - cy) ** 2 > R * R:
        return (0, 0, 0, 0)  # outside the rounded corners
    if any(bx <= x < bx + 110 and top <= y < 820 for bx, top in BARS):
        return FG
    return BG


def png(path: Path) -> None:
    rows = b"".join(b"\x00" + b"".join(bytes(pixel(x, y)) for x in range(N)) for y in range(N))

    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))

    ihdr = struct.pack(">IIBBBBB", N, N, 8, 6, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(rows, 9))
        + chunk(b"IEND", b"")
    )


if __name__ == "__main__":
    png(Path(sys.argv[1] if len(sys.argv) > 1 else "src-tauri/app-icon.png"))
