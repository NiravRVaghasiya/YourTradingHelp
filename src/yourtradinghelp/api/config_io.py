"""Reading and writing `yourtradinghelp.yaml` and `.env` for the Settings routes (spec 8.2, 9.1).

Writes are validated first (the whole merged document goes through `parse_config`, which also
refuses a literal secret under a secret-looking key), the old file is kept as `.bak`, and the
new one replaces it atomically. Secret values only ever go to `.env`, never to YAML or a log.
"""

from __future__ import annotations

import copy
import os
import re
import tempfile
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

import yaml

from yourtradinghelp.core.config import Config, ConfigError, parse_config

SECRET_NAMES = [
    "GEMINI_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
    "MISTRAL_API_KEY", "HF_TOKEN", "FRED_API_KEY", "FINNHUB_API_KEY", "EIA_API_KEY", "ALPACA_KEY_ID",
    "ALPACA_SECRET", "TELEGRAM_BOT_TOKEN", "SLACK_WEBHOOK_URL", "SMTP_PASSWORD",
]  # fmt: skip
SECRET_VALUE_MAX = 512
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
# custom OpenAI-compatible providers get YOURTRADINGHELP_LLM_<ID>_API_KEY (spec 9.1)
CUSTOM_KEY = re.compile(r"YOURTRADINGHELP_LLM_[A-Z0-9_]{1,64}_API_KEY")


def deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Mappings merge key by key; every other value (lists included) is replaced."""
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_raw(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return raw


def write_config(path: Path, raw: dict[str, Any]) -> Config:
    """Validate `raw`, then write it. Comments in the old file are lost (kept in `.bak`)."""
    cfg = parse_config(raw)  # raises ConfigError, nothing is written
    text = yaml.safe_dump(raw, sort_keys=False, allow_unicode=True)
    _atomic_write(path.with_suffix(path.suffix + ".bak"), path.read_text(encoding="utf-8"))
    _atomic_write(path, text)
    return cfg


def make_private(path: Path) -> None:
    """Only the owner may read `path`: mode 0600 on POSIX; on Windows, where chmod cannot do
    that, the inherited ACL is replaced by one entry for the current user."""
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    if os.name == "nt":
        import getpass
        import subprocess

        # qualified: a bare user name can resolve to a same-named computer account instead
        dom = os.environ.get("USERDOMAIN")
        user = f"{dom}\\{getpass.getuser()}" if dom else getpass.getuser()
        # /reset drops explicit entries (e.g. SYSTEM, Administrators from the creator's
        # default ACL), which /inheritance:r alone keeps
        subprocess.run(["icacls", str(path), "/reset"], check=False, capture_output=True)
        subprocess.run(
            ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:F"],
            check=False, capture_output=True,
        )  # fmt: skip


def _atomic_write(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ---- secrets -------------------------------------------------------------------------------
def secret_name_ok(name: str, allowed: list[str]) -> bool:
    return name in allowed or bool(CUSTOM_KEY.fullmatch(name))


def secret_value_problem(value: str) -> str | None:
    """One line, 1 to 512 characters, no control characters (spec 8.2). Never echoes the value."""
    if not value:
        return "value is empty"
    if len(value) > SECRET_VALUE_MAX:
        return f"value is longer than {SECRET_VALUE_MAX} characters"
    if _CONTROL.search(value):
        return "value must be one line without control characters"
    return None


def _quote(value: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_./:@+\-=,]+", value):
        return value
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def parse_dotenv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, _, v = s.partition("=")
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] == '"':
            v = re.sub(r"\\(.)", r"\1", v[1:-1])
        elif len(v) >= 2 and v[0] == v[-1] == "'":
            v = v[1:-1]
        if k:
            out[k] = v
    return out


def load_dotenv(path: Path, environ: MutableMapping[str, str] | None = None) -> list[str]:
    """Copy `.env` entries with a value into the environment; a variable already set wins."""
    env = os.environ if environ is None else environ
    if not path.is_file():
        return []
    loaded = []
    for k, v in parse_dotenv(path.read_text(encoding="utf-8")).items():
        if v and k not in env:
            env[k] = v
            loaded.append(k)
    return loaded


def set_dotenv_value(path: Path, name: str, value: str) -> None:
    """Replace the `name=` line (or append one), keeping every other line as it was."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    new = f"{name}={_quote(value)}"
    for i, line in enumerate(lines):
        if line.split("=", 1)[0].strip() == name and not line.lstrip().startswith("#"):
            lines[i] = new
            break
    else:
        lines.append(new)
    _atomic_write(path, "\n".join(lines) + "\n")
    make_private(path)
