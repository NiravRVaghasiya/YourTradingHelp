"""Keychain naming shared with the Rust shell (D97)."""

from __future__ import annotations

import subprocess
import sys

import pytest

from yourtradinghelp import secrets_store
from yourtradinghelp.secrets_store import KeyringStore, service_for


def test_service_name_per_platform() -> None:
    # Rust keyring 3 on Windows reads target "<user>.<service>"; Python uses the service as target
    assert service_for("FRED_API_KEY", "win32") == "FRED_API_KEY.YourTradingHelp"
    assert service_for("FRED_API_KEY", "darwin") == "YourTradingHelp"
    assert service_for("FRED_API_KEY", "linux") == "YourTradingHelp"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Credential Manager only")
def test_windows_target_is_what_the_rust_crate_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("keyring")
    monkeypatch.setattr(
        secrets_store, "SERVICE", "YourTradingHelpTestProbe"
    )  # never the real entries
    try:
        store = KeyringStore()
    except secrets_store.KeychainUnavailable:
        pytest.skip("no keychain backend")
    names = ("PROBE_A", "PROBE_B")
    try:
        for n in names:
            store.set(n, "dummy-not-a-secret")
        assert [store.get(n) for n in names] == ["dummy-not-a-secret"] * 2
        out = subprocess.run(["cmdkey", "/list"], capture_output=True, text=True).stdout
        targets = {
            ln.split("target=", 1)[1].strip()
            for ln in out.splitlines()
            if "YourTradingHelpTestProbe" in ln
        }
        assert targets == {"PROBE_A.YourTradingHelpTestProbe", "PROBE_B.YourTradingHelpTestProbe"}
    finally:
        for n in names:
            store.delete(n)
    assert store.get("PROBE_A") is None
