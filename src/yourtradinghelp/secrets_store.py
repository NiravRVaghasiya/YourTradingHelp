"""Keys in the OS keychain for desktop mode (spec 8.4, 8.5, 9.1).

Windows Credential Manager, macOS Keychain and the Linux Secret Service are reached through the
optional `keyring` package (`pip install keyring`, extra `desktop`). Entries are stored under
service `YourTradingHelp` with the secret's environment name as the user name, e.g. `FRED_API_KEY`.
The Tauri shell reads the same entries at start-up and sends them to the sidecar over stdin
(`engine_main.py`); the sidecar writes them when Settings saves a key.

On Windows the Python service is `<NAME>.YourTradingHelp` (see `service_for`, DEVIATIONS D97): checked
against the real Credential Manager and the keyring 3.6.3 crate source, not against a built
shell (no MSVC linker on the build host). macOS Keychain and Linux Secret Service: not verified.
The in-memory store used by the tests follows the same interface.
"""

from __future__ import annotations

import sys
from typing import Protocol

from yourtradinghelp.api.config_io import SECRET_NAMES, secret_name_ok

SERVICE = "YourTradingHelp"


def service_for(name: str, platform: str = sys.platform) -> str:
    """The keyring service name for one secret, so the Rust shell finds what Python wrote.

    Windows Credential Manager keys an entry by one target string. Python `keyring` uses the
    service as the target (and `<user>@<service>` once a second user shares it); the Rust
    `keyring` 3 crate reads `<user>.<service>`. Using `<NAME>.YourTradingHelp` as the Python service
    makes both the same string. macOS and Linux key by (service, user), so they keep `YourTradingHelp`.
    """
    return f"{name}.{SERVICE}" if platform == "win32" else SERVICE


def SECRET_NAME_OK(name: str) -> bool:  # noqa: N802 - used like a constant predicate
    return secret_name_ok(name, SECRET_NAMES)


class KeychainUnavailable(RuntimeError):
    """No usable OS keychain (the `keyring` package or its backend is missing)."""


class SecretStore(Protocol):
    def get(self, name: str) -> str | None: ...
    def set(self, name: str, value: str) -> None: ...
    def delete(self, name: str) -> None: ...


class MemoryStore:
    def __init__(self) -> None:
        self.items: dict[str, str] = {}

    def get(self, name: str) -> str | None:
        return self.items.get(name)

    def set(self, name: str, value: str) -> None:
        self.items[name] = value

    def delete(self, name: str) -> None:
        self.items.pop(name, None)


class KeyringStore:
    def __init__(self) -> None:
        try:
            import keyring
            from keyring.backends import fail
        except ImportError as e:
            raise KeychainUnavailable("the keyring package is not installed") from e
        if isinstance(keyring.get_keyring(), fail.Keyring):
            raise KeychainUnavailable("no OS keychain backend is available")
        self._k = keyring

    def get(self, name: str) -> str | None:
        v = self._k.get_password(service_for(name), name)
        return None if v is None else str(v)  # typed with or without the optional keyring

    def set(self, name: str, value: str) -> None:
        self._k.set_password(service_for(name), name, value)

    def delete(self, name: str) -> None:
        try:
            self._k.delete_password(service_for(name), name)
        except self._k.errors.PasswordDeleteError:
            pass


def read_all(store: SecretStore) -> dict[str, str]:
    """Every known key that is set, for the shell's handshake."""
    out: dict[str, str] = {}
    for n in SECRET_NAMES:
        v = store.get(n)
        if v:
            out[n] = v
    return out
