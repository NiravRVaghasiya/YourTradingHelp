"""Week 5 security tests: sessions, CSRF, login, TOTP, lock-out, hosted start-up, WebSocket origin."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from typer.testing import CliRunner

from yourtradinghelp.api.auth import (
    PRUNE_AT,
    AuthState,
    hash_password,
    new_totp_secret,
    set_password,
    totp_code,
    verify_password,
    verify_totp,
)
from yourtradinghelp.api.main import HostedStartError, create_app
from yourtradinghelp.cli import app as cli_app

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "t-123"
V1 = "/api/v1"
PASSWORD = "correct horse battery"
DOMAIN = "https://yourtradinghelp.example"


# ---- primitives ---------------------------------------------------------------------------
def test_scrypt_hash_roundtrip_and_salt() -> None:
    h = hash_password(PASSWORD)
    assert verify_password(PASSWORD, h) and not verify_password(PASSWORD + "x", h)
    assert hash_password(PASSWORD) != h and PASSWORD not in h
    assert not verify_password(PASSWORD, "garbage")


def test_totp_matches_rfc_6238_vector_and_allows_one_step_of_drift() -> None:
    secret = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"  # ASCII "12345678901234567890"
    assert totp_code(secret, 59, digits=8) == "94287082"  # RFC 6238 appendix B (SHA-1)
    assert totp_code(secret, 59) == "287082"
    assert verify_totp(secret, "287082", 59 + 30) and not verify_totp(secret, "287082", 59 + 95)
    assert not verify_totp(secret, "000000", 59) and len(new_totp_secret()) == 32


def test_progressive_delay_then_lockout_then_notice() -> None:
    now = [1000.0]
    told: list[str] = []
    st = AuthState(max_attempts=3, clock=lambda: now[0], notify=told.append)
    key = ("1.2.3.4", "owner")
    assert st.check_allowed(key) == 0
    st.failure(key)
    assert st.check_allowed(key) == 1  # 2^0 s
    now[0] += 1
    st.failure(key)
    assert st.check_allowed(key) == 2
    now[0] += 2
    st.failure(key)  # third failure: locked for 60 s, owner told once
    assert st.check_allowed(key) == 60 and len(told) == 1 and "1.2.3.4" in told[0]
    now[0] += 61
    assert st.check_allowed(key) == 0
    for _ in range(3):
        now[0] += 5
        st.failure(key)
    assert st.check_allowed(key) == 120  # the lock grows
    assert st.check_allowed(("9.9.9.9", "owner")) == 0  # another address is not locked out


# ---- hosted app ---------------------------------------------------------------------------
def make_env(tmp_path: Path, mode: str, domain: str | None = DOMAIN) -> tuple[Path, Path]:
    shutil.copytree(ROOT / "config", tmp_path / "config")
    cf = tmp_path / "config" / "yourtradinghelp.yaml"
    doc = yaml.safe_load(cf.read_text(encoding="utf-8"))
    doc["data"].update({"primary": "synthetic", "fallback": None})
    doc["app"].update(
        {"mode": mode, "domain": domain, "host": "0.0.0.0" if mode == "hosted" else "127.0.0.1"}
    )
    cf.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    assert CliRunner().invoke(cli_app, ["init", "--config", str(cf)]).exit_code == 0
    return tmp_path / "data", cf


@pytest.fixture()
def hosted(tmp_path: Path):  # type: ignore[no-untyped-def]
    data, cf = make_env(tmp_path, "hosted")
    set_password(data, PASSWORD)
    app = create_app(data, cf, token=TOKEN, write_cli_token=False)
    with TestClient(app, base_url=DOMAIN) as c:
        yield c, app, data


def test_hosted_refuses_to_start_without_password_or_https(tmp_path: Path) -> None:
    data, cf = make_env(tmp_path / "a", "hosted")
    with pytest.raises(HostedStartError, match="password"):
        create_app(data, cf, write_cli_token=False)
    set_password(data, PASSWORD)
    data2, cf2 = make_env(tmp_path / "b", "hosted", domain="http://yourtradinghelp.example")
    set_password(data2, PASSWORD)
    with pytest.raises(HostedStartError, match="https"):
        create_app(data2, cf2, write_cli_token=False)
    with pytest.raises(ValueError, match="at least"):
        set_password(data, "short")


def test_hosted_requires_login_and_ignores_the_bearer_token(hosted: Any) -> None:
    c, _app, _ = hosted
    assert c.get(f"{V1}/status").status_code == 401
    assert c.get(f"{V1}/status", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 401
    assert c.get("/health").status_code == 200  # the one open route
    me = c.get(f"{V1}/auth/me")  # the web app picks the password form from this header
    assert me.status_code == 401 and me.headers["x-yourtradinghelp-mode"] == "hosted"


def test_login_sets_a_hardened_cookie_and_csrf_guards_writes(hosted: Any) -> None:
    c, _app, _ = hosted
    r = c.post(f"{V1}/auth/login", json={"password": PASSWORD})
    assert r.status_code == 200
    sc = r.headers["set-cookie"].lower()
    assert "httponly" in sc and "secure" in sc and "samesite=strict" in sc
    csrf = r.json()["csrf"]
    assert c.get(f"{V1}/status").status_code == 200  # reads need only the cookie
    body = {"column_map": {}}
    no = c.put(f"{V1}/settings", json=body)  # a write without the CSRF value
    assert no.status_code == 403
    bad = c.put(f"{V1}/settings", json=body, headers={"X-YourTradingHelp-CSRF": "wrong"})
    assert bad.status_code == 403
    ok = c.put(
        f"{V1}/settings", json={"costs": {"fee_bps": 11}}, headers={"X-YourTradingHelp-CSRF": csrf}
    )
    assert ok.status_code == 200
    assert c.post(f"{V1}/auth/logout", headers={"X-YourTradingHelp-CSRF": csrf}).status_code == 200
    assert c.get(f"{V1}/status").status_code == 401  # the session is gone


def test_wrong_password_and_unknown_cause_look_the_same(hosted: Any) -> None:
    c, _app, _ = hosted
    r = c.post(f"{V1}/auth/login", json={"password": "wrong password!"})
    assert r.status_code == 401 and r.json() == {"detail": "invalid credentials"}
    assert "set-cookie" not in r.headers


def test_lockout_applies_even_to_the_right_password_and_tells_the_owner(hosted: Any) -> None:
    c, app, _ = hosted
    st: AuthState = app.state.auth
    now = [5000.0]
    told: list[str] = []
    st.clock, st.notify = lambda: now[0], told.append
    for _ in range(st.max_attempts):
        assert c.post(f"{V1}/auth/login", json={"password": "nope nope nope"}).status_code in (
            401,
            429,
        )
        now[0] += 31  # past each progressive delay
    r = c.post(f"{V1}/auth/login", json={"password": PASSWORD})
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0 and len(told) == 1
    now[0] += 61
    assert c.post(f"{V1}/auth/login", json={"password": PASSWORD}).status_code == 200


def test_totp_is_required_when_a_secret_is_set(tmp_path: Path) -> None:
    data, cf = make_env(tmp_path, "hosted")
    secret = set_password(data, PASSWORD, totp=True)
    assert secret
    app = create_app(data, cf, write_cli_token=False)
    with TestClient(app, base_url=DOMAIN) as c:
        st: AuthState = app.state.auth
        st.clock = lambda: 1_700_000_000.0
        assert c.post(f"{V1}/auth/login", json={"password": PASSWORD}).status_code == 401
        st.attempts.clear()
        good = totp_code(secret, 1_700_000_000.0)
        r = c.post(f"{V1}/auth/login", json={"password": PASSWORD, "totp": good})
        assert r.status_code == 200 and r.json()["totp"] is True
        st.clock = lambda: 1_700_000_020.0  # same code, still inside the window: a replay
        r = c.post(f"{V1}/auth/login", json={"password": PASSWORD, "totp": good})
        assert r.status_code == 401
        st.attempts.clear()
        st.clock = lambda: 1_700_000_030.0  # the next code is fine
        nxt = totp_code(secret, 1_700_000_030.0)
        assert (
            c.post(f"{V1}/auth/login", json={"password": PASSWORD, "totp": nxt}).status_code == 200
        )


def test_quiet_failed_login_entries_are_dropped() -> None:
    now = [0.0]
    st = AuthState(clock=lambda: now[0])
    for i in range(PRUNE_AT + 1):
        st.failure((f"10.0.{i // 256}.{i % 256}", "owner"))
    now[0] = 2 * 3600.0  # an hour after every back-off ended
    st.failure(("1.2.3.4", "owner"))
    assert list(st.attempts) == [("1.2.3.4", "owner")]


def test_host_header_and_websocket_origin_checks(hosted: Any) -> None:
    c, _app, _ = hosted
    assert c.get("/health", headers={"Host": "evil.example"}).status_code == 400  # DNS rebinding
    c.post(f"{V1}/auth/login", json={"password": PASSWORD})
    with pytest.raises(WebSocketDisconnect):  # right session, wrong Origin
        with c.websocket_connect(
            "wss://yourtradinghelp.example/ws", headers={"origin": "https://evil.example"}
        ):
            pass
    with pytest.raises(WebSocketDisconnect):  # hosted: an upgrade with no Origin is refused
        with c.websocket_connect("wss://yourtradinghelp.example/ws"):
            pass
    with c.websocket_connect("wss://yourtradinghelp.example/ws", headers={"origin": DOMAIN}) as ws:
        assert ws.receive_json()["type"] == "hello"
    c.cookies.clear()
    with pytest.raises(WebSocketDisconnect):  # right Origin, no session
        with c.websocket_connect("wss://yourtradinghelp.example/ws", headers={"origin": DOMAIN}):
            pass


def test_secrets_cannot_be_read_or_written_in_hosted_mode(hosted: Any) -> None:
    c, _app, _ = hosted
    csrf = c.post(f"{V1}/auth/login", json={"password": PASSWORD}).json()["csrf"]
    r = c.put(
        f"{V1}/secrets/FRED_API_KEY",
        json={"value": "abc123"},
        headers={"X-YourTradingHelp-CSRF": csrf},
    )
    assert r.status_code == 405
    assert "abc123" not in c.get(f"{V1}/settings").text


# ---- local mode: token exchange ---------------------------------------------------------------
@pytest.fixture()
def local(tmp_path: Path):  # type: ignore[no-untyped-def]
    data, cf = make_env(tmp_path, "local", domain=None)
    app = create_app(data, cf, token=TOKEN, allowed_hosts=["testserver"], write_cli_token=False)
    with TestClient(app) as c:
        yield c


def test_local_token_exchange_gives_a_cookie_session_with_csrf(local: Any) -> None:
    c = local
    assert c.post(f"{V1}/auth/session", json={"token": "wrong"}).status_code == 401
    c.app.state.auth.attempts.clear()  # skip the one-second delay a failure causes
    r = c.post(f"{V1}/auth/session", json={"token": TOKEN})
    assert r.status_code == 200 and "httponly" in r.headers["set-cookie"].lower()
    csrf = r.json()["csrf"]
    assert "secure" not in r.headers["set-cookie"].lower()  # plain http on loopback
    assert c.get(f"{V1}/status").status_code == 200  # cookie alone reads
    assert c.put(f"{V1}/settings", json={"costs": {"fee_bps": 9}}).status_code == 403
    ok = c.put(
        f"{V1}/settings", json={"costs": {"fee_bps": 9}}, headers={"X-YourTradingHelp-CSRF": csrf}
    )
    assert ok.status_code == 200
    # the bearer token still works without a CSRF value: no ambient credential, no forgery
    c.cookies.clear()
    h = {"Authorization": f"Bearer {TOKEN}"}
    assert c.put(f"{V1}/settings", json={"costs": {"fee_bps": 10}}, headers=h).status_code == 200


def test_local_exchange_is_rate_limited(local: Any) -> None:
    codes = [local.post(f"{V1}/auth/session", json={"token": "x"}).status_code for _ in range(4)]
    assert codes[0] == 401 and 429 in codes
    assert local.post(f"{V1}/auth/login", json={"password": PASSWORD}).status_code == 404
