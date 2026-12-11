"""Paper safety guard (spec 6.10, `guard.py`).

There is no live-trading code path. This module is the single place that decides whether a
paper order may be sent, and it refuses every live URL and every live-key shape.

* URL: parsed, scheme must be https, host must equal `paper-api.alpaca.markets` exactly (no
  substring match), no user info, no query, default port, path empty or `/v2`.
* Keys: Alpaca paper key ids start with `PK`; live key ids start with `AK` (or `CK` for
  broker/OAuth keys). Anything that is not `PK` + alphanumerics is refused.
* Environment base-URL overrides (`APCA_API_BASE_URL`, `ALPACA_BASE_URL`) are never read.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit

from yourtradinghelp.paper.types import PaperGuardError

PAPER_HOST = "paper-api.alpaca.markets"
PAPER_BASE = f"https://{PAPER_HOST}"
_PAPER_KEY = re.compile(r"^PK[A-Z0-9]{6,}$")


def validate_paper_url(url: str) -> str:
    """Return the normalised paper base URL, or raise `PaperGuardError`."""
    if not isinstance(url, str) or not url or url != url.strip():
        raise PaperGuardError("the broker URL is empty or has stray whitespace")
    try:
        u = urlsplit(url)
        port = u.port
    except ValueError as e:
        raise PaperGuardError(f"the broker URL is not valid: {e}") from e
    if u.scheme != "https":
        raise PaperGuardError("the broker URL must use https")
    if u.hostname != PAPER_HOST or u.netloc.lower() != (u.hostname or ""):
        raise PaperGuardError(
            f"refusing broker host {u.netloc!r}: only {PAPER_HOST} is allowed (paper only)"
        )
    if u.username or u.password or port not in (None, 443):
        raise PaperGuardError("the broker URL must not carry credentials or a port")
    if u.query or u.fragment or u.path.rstrip("/") not in ("", "/v2"):
        raise PaperGuardError("the broker URL must be the bare paper base URL")
    return PAPER_BASE


def validate_paper_key(key_id: str) -> str:
    if not _PAPER_KEY.match(key_id or ""):
        raise PaperGuardError(
            "refusing this key id: Alpaca paper key ids start with 'PK'. A key that does not "
            "look like a paper key (a live key starts with 'AK') is never used"
        )
    return key_id


def config_problems(paper_cfg: Any, env: dict[str, str] | None = None) -> list[str]:
    """Config validation: reasons the paper settings cannot be used (empty list = fine)."""
    out: list[str] = []
    env = env or {}
    if paper_cfg.broker == "alpaca_paper":
        kid = env.get("ALPACA_KEY_ID", "")
        if kid:
            try:
                validate_paper_key(kid)
            except PaperGuardError as e:
                out.append(str(e))
    return out


def paper_allowed(cfg: Any, profile: Any) -> str | None:
    """None when the profile may trade on paper by configuration, else the reason it may not.

    All three must hold: `paper.enabled`, the profile's `paper_enabled`, and the profile listed
    in `paper.profiles`. The session must also be started and not killed (checked by the engine).
    """
    if not cfg.paper.enabled:
        return "paper.enabled is false"
    if not profile.paper_enabled:
        return f"profile {profile.id} has paper_enabled: false"
    if profile.id not in cfg.paper.profiles:
        return f"profile {profile.id} is not listed in paper.profiles"
    return None
