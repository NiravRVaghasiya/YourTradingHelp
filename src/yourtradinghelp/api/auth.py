"""Sessions, login, TOTP, CSRF and login rate limiting (spec 8.4, 8.6).

* **Local and desktop:** `POST /auth/session {token}` exchanges the per-run token for an httpOnly
  `yourtradinghelp_session` cookie and returns a CSRF value. The bearer token keeps working.
* **Hosted:** `POST /auth/login {password, totp?}`; the bearer token is not accepted. Passwords
  are hashed with scrypt (`hashlib.scrypt`, stdlib) and TOTP is RFC 6238 (SHA-1, 6 digits,
  30 s, one step of drift) done with `hmac`; the spec names argon2, which needs a package that is
  not installed here (DEVIATIONS 89). The hash and the TOTP secret live in `<data>/auth.json`.
* **CSRF:** a request that authenticates with the cookie and is not GET, HEAD or OPTIONS must send
  `X-YourTradingHelp-CSRF` equal to the session's value.
* **Rate limit:** each failure from an (ip, user) pair delays the next attempt by 2^(n-1)
  seconds (cap 30 s). After `max_login_attempts` failures the pair is locked for a growing
  period (60 s, doubling, cap 1 h) and the owner is told on their alert channels. The lock is per
  (ip, user), so an attacker elsewhere cannot lock the owner out.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel

from yourtradinghelp.api.config_io import make_private

COOKIE = "yourtradinghelp_session"
CSRF_HEADER = "x-yourtradinghelp-csrf"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
SCRYPT = {"n": 2**14, "r": 8, "p": 1}
MIN_PASSWORD = 12
USER = "owner"
PRUNE_AT = 1000  # failed-login entries kept before quiet ones are dropped
_LOGIN = threading.Lock()  # a TOTP step is checked and recorded as one step


# ---- passwords and TOTP --------------------------------------------------------------------
def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, dklen=32, **SCRYPT)
    return f"scrypt${SCRYPT['n']}${SCRYPT['r']}${SCRYPT['p']}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, dk = stored.split("$")
        cand = hashlib.scrypt(
            password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p), dklen=32
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(cand, bytes.fromhex(dk))


def new_totp_secret() -> str:
    return base64.b32encode(os.urandom(20)).decode().rstrip("=")


def totp_code(secret: str, at: float, step: int = 30, digits: int = 6) -> str:
    key = base64.b32decode(secret + "=" * (-len(secret) % 8), casefold=True)
    mac = hmac.new(key, struct.pack(">Q", int(at // step)), hashlib.sha1).digest()
    off = mac[-1] & 0x0F
    num = (struct.unpack(">I", mac[off : off + 4])[0] & 0x7FFFFFFF) % 10**digits
    return f"{num:0{digits}d}"


def totp_step(secret: str, code: str, at: float, drift: int = 1) -> int | None:
    """The 30-second step the code belongs to, or None when it matches no step in the window."""
    code = code.strip()
    for k in range(-drift, drift + 1):
        if hmac.compare_digest(totp_code(secret, at + k * 30), code):
            return int((at + k * 30) // 30)
    return None


def verify_totp(secret: str, code: str, at: float, drift: int = 1) -> bool:
    return totp_step(secret, code, at, drift) is not None


# ---- stored credentials --------------------------------------------------------------------
def auth_path(data_dir: Path) -> Path:
    return data_dir / "auth.json"


def load_auth(data_dir: Path) -> dict[str, Any]:
    p = auth_path(data_dir)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def save_auth(data_dir: Path, doc: dict[str, Any]) -> None:
    p = auth_path(data_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.touch()
    make_private(tmp)  # before the secret is written, so it is never readable by others
    tmp.write_text(json.dumps(doc), encoding="utf-8")
    os.replace(tmp, p)


def set_password(data_dir: Path, password: str, *, totp: bool = False) -> str | None:
    """Store a new password hash (and a new TOTP secret when `totp`); returns the secret."""
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"the password needs at least {MIN_PASSWORD} characters")
    doc = load_auth(data_dir)
    doc["password_hash"] = hash_password(password)
    if totp:
        doc["totp_secret"] = new_totp_secret()
    save_auth(data_dir, doc)
    return doc.get("totp_secret")


# ---- sessions and rate limiting --------------------------------------------------------------
@dataclass
class Session:
    csrf: str
    expires: float


@dataclass
class Attempts:
    failures: int = 0
    next_ok: float = 0.0
    locked_until: float = 0.0
    lockouts: int = 0


@dataclass
class AuthState:
    max_attempts: int = 5
    ttl_s: float = 12 * 3600
    clock: Callable[[], float] = time.time
    notify: Callable[[str], None] = lambda _m: None
    sessions: dict[str, Session] = field(default_factory=dict)
    attempts: dict[tuple[str, str], Attempts] = field(default_factory=dict)

    def new_session(self) -> tuple[str, Session]:
        now = self.clock()
        self.sessions = {k: s for k, s in self.sessions.items() if s.expires > now}
        sid = secrets.token_urlsafe(32)
        s = Session(csrf=secrets.token_urlsafe(24), expires=now + self.ttl_s)
        self.sessions[sid] = s
        return sid, s

    def session(self, sid: str | None) -> Session | None:
        s = self.sessions.get(sid or "")
        if s is None or s.expires <= self.clock():
            self.sessions.pop(sid or "", None)
            return None
        return s

    def check_allowed(self, key: tuple[str, str]) -> int:
        """Seconds the caller must still wait (0 = go ahead)."""
        a, now = self.attempts.get(key), self.clock()
        if a is None:
            return 0
        wait = max(a.locked_until, a.next_ok) - now
        return max(0, int(wait) + (1 if wait % 1 else 0))

    def failure(self, key: tuple[str, str]) -> None:
        now = self.clock()
        if len(self.attempts) > PRUNE_AT:  # many addresses: forget those quiet for an hour
            self.attempts = {
                k: v
                for k, v in self.attempts.items()
                if max(v.next_ok, v.locked_until) + 3600 > now
            }
        a = self.attempts.setdefault(key, Attempts())
        a.failures += 1
        a.next_ok = now + min(2 ** (a.failures - 1), 30)
        if a.failures >= self.max_attempts:
            secs = min(60 * 2**a.lockouts, 3600)
            a.lockouts, a.failures, a.locked_until = a.lockouts + 1, 0, now + secs
            self.notify(
                f"YourTradingHelp: {self.max_attempts} failed logins for '{key[1]}' from {key[0]}; "
                f"login from that address is locked for {secs} seconds."
            )

    def success(self, key: tuple[str, str]) -> None:
        self.attempts.pop(key, None)


class LoginIn(BaseModel):
    password: str
    totp: str | None = None


class ExchangeIn(BaseModel):
    token: str


def _cookie(resp: Response, sid: str, ttl: float, secure: bool) -> None:
    resp.set_cookie(
        COOKIE, sid, max_age=int(ttl), httponly=True, secure=secure, samesite="strict", path="/"
    )


def csrf_ok(request: Request, session: Session) -> bool:
    if request.method in SAFE_METHODS:
        return True
    sent = request.headers.get(CSRF_HEADER, "")
    return hmac.compare_digest(sent.encode(), session.csrf.encode())


def register_auth_routes(
    app: FastAPI,
    p: str,
    *,
    state: AuthState,
    mode: str,
    data_dir: Path,
    run_token: Callable[[], str],
    trust_proxy: bool,
) -> None:
    secure = mode == "hosted"

    def client_ip(request: Request) -> str:
        if trust_proxy:  # behind Caddy only: it sets X-Forwarded-For
            fwd = request.headers.get("x-forwarded-for", "")
            if fwd:
                return fwd.split(",")[-1].strip()
        return request.client.host if request.client else "unknown"

    @app.post(f"{p}/auth/session", tags=["auth"])
    def exchange(body: ExchangeIn, request: Request, response: Response) -> dict[str, Any]:
        if mode == "hosted":
            raise HTTPException(404, "hosted mode uses /auth/login")
        key = (client_ip(request), "token")
        wait = state.check_allowed(key)
        if wait:
            raise HTTPException(429, "too many attempts", headers={"Retry-After": str(wait)})
        if not hmac.compare_digest(body.token.encode(), run_token().encode()):
            state.failure(key)
            raise HTTPException(401, "invalid token")
        state.success(key)
        sid, s = state.new_session()
        _cookie(response, sid, state.ttl_s, secure)
        return {"csrf": s.csrf, "mode": mode}

    @app.post(f"{p}/auth/login", tags=["auth"])
    def login(body: LoginIn, request: Request, response: Response) -> dict[str, Any]:
        if mode != "hosted":
            raise HTTPException(404, "login is for hosted mode")
        key = (client_ip(request), USER)
        wait = state.check_allowed(key)
        if wait:
            raise HTTPException(
                429, "too many attempts; try again later", headers={"Retry-After": str(wait)}
            )
        with _LOGIN:
            doc = load_auth(data_dir)
            ok = verify_password(body.password, doc.get("password_hash", "x$0$0$0$00$00"))
            if ok and doc.get("totp_secret"):
                step = totp_step(doc["totp_secret"], body.totp or "", state.clock())
                # RFC 6238 5.2: a code that was accepted once is refused after (no replay)
                ok = step is not None and step > int(doc.get("totp_last_step", -1))
                if ok:
                    doc["totp_last_step"] = step
                    save_auth(data_dir, doc)
            if not ok:
                state.failure(key)
                raise HTTPException(401, "invalid credentials")  # same answer for every cause
        state.success(key)
        sid, s = state.new_session()
        _cookie(response, sid, state.ttl_s, secure)
        return {"csrf": s.csrf, "mode": mode, "totp": bool(doc.get("totp_secret"))}

    @app.post(f"{p}/auth/logout", tags=["auth"])
    def logout(request: Request, response: Response) -> dict[str, bool]:
        sid = request.cookies.get(COOKIE)
        s = state.session(sid)
        if s is not None:
            if not csrf_ok(request, s):
                raise HTTPException(403, "missing or invalid CSRF value")
            state.sessions.pop(sid or "", None)
        response.delete_cookie(COOKIE, path="/")
        return {"ok": True}

    @app.get(f"{p}/auth/me", tags=["auth"])
    def me(request: Request) -> dict[str, Any]:
        s = state.session(request.cookies.get(COOKIE))
        if s is None:
            # the header tells the web app which sign-in form to show (token or password)
            raise HTTPException(401, "not signed in", headers={"X-YourTradingHelp-Mode": mode})
        return {"mode": mode, "csrf": s.csrf}
