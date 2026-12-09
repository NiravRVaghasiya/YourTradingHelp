"""Deterministic identifiers and hashes (spec 3.1, 6.10, section 10 reproducibility)."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


def utc_iso(ts: datetime) -> str:
    """Canonical text form of a UTC instant. Naive datetimes are rejected."""
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError("naive datetime: every instant must be timezone-aware (UTC)")
    return ts.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def stable_hash(*parts: object, length: int = 16) -> str:
    """sha256 over the canonical text of the parts (never Python's salted hash())."""
    text = "\x1f".join(utc_iso(p) if isinstance(p, datetime) else str(p) for p in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def scan_id(profile_id: str, bar_close_ts: datetime) -> str:
    """Scheduled-scan id = hash(profile_id, bar close_ts): reruns reuse it (spec 3.1)."""
    return stable_hash("scan", profile_id, bar_close_ts)


def frame_hash(df: pd.DataFrame) -> str:
    """Hash of a bars frame (used for scans.bars_hash) independent of row order."""
    if df.empty:
        return stable_hash("empty")
    d = df.reset_index() if df.index.name else df
    d = d.sort_values(list(d.columns[:1])).reset_index(drop=True)
    payload = d.to_csv(index=False, float_format="%.12g", date_format="%Y-%m-%dT%H:%M:%SZ")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _jsonable(x: Any) -> Any:
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, datetime):
        return utc_iso(x)
    if hasattr(x, "item"):  # numpy scalar
        return _jsonable(x.item())
    return x


def canonical_json(obj: Any) -> str:
    """Stable JSON text; non-finite floats become null so DuckDB JSON columns accept them."""
    return json.dumps(_jsonable(obj), sort_keys=True, separators=(",", ":"), default=str)


def config_hash(config_dump: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(config_dump).encode("utf-8")).hexdigest()[:16]


def code_version(repo: Path | None = None) -> str:
    """Git SHA of the working tree, or 'unknown' when git is unavailable."""
    cwd = repo or Path(__file__).resolve().parent
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and sha else "unknown"
