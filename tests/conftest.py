from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def config_path() -> Path:
    return ROOT / "config" / "yourtradinghelp.yaml"


@pytest.fixture(autouse=True)
def _no_auto_fetch(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Scans in tests run on the bars a test stored; they never download (D166). A test that
    checks the download itself is marked `auto_fetch`."""
    if "auto_fetch" not in request.keywords:
        monkeypatch.setattr("yourtradinghelp.cli.fetch_before_scan", lambda *a, **k: None)
