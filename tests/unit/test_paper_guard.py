"""Paper guard (spec 11.2.1): the Alpaca adapter refuses every non-paper URL and live-key shape,
and with no keys nothing opens a network connection."""

from __future__ import annotations

import socket
import urllib.request
from pathlib import Path

import pytest

from tests.fake_alpaca import FakeAlpaca
from yourtradinghelp.core.config import ConfigError, load_config, parse_config
from yourtradinghelp.paper.alpaca_paper import AlpacaPaperBroker, build_broker
from yourtradinghelp.paper.guard import PAPER_BASE, validate_paper_key, validate_paper_url
from yourtradinghelp.paper.types import PaperGuardError

ROOT = Path(__file__).resolve().parents[2]
KEY, SECRET = "PKTEST000000000000", "fake-secret"

LIVE_URLS = [
    "https://api.alpaca.markets",
    "https://api.alpaca.markets/v2",
    "http://paper-api.alpaca.markets",
    "https://paper-api.alpaca.markets.evil.com",
    "https://evil.com/paper-api.alpaca.markets",
    "https://paper-api.alpaca.markets@evil.com",
    "https://user:pw@paper-api.alpaca.markets",
    "https://paper-api.alpaca.markets:8443",
    "https://xpaper-api.alpaca.markets",
    "https://paper-api.alpaca.markets/v2/orders",
    "https://paper-api.alpaca.markets?x=1",
    " https://paper-api.alpaca.markets",
    "",
    "ftp://paper-api.alpaca.markets",
]


@pytest.mark.parametrize("url", LIVE_URLS)
def test_every_non_paper_url_is_refused(url: str) -> None:
    with pytest.raises(PaperGuardError):
        validate_paper_url(url)
    with pytest.raises(PaperGuardError):
        AlpacaPaperBroker(KEY, SECRET, FakeAlpaca(), base_url=url)


@pytest.mark.parametrize(
    "url", [PAPER_BASE, PAPER_BASE + "/", PAPER_BASE + "/v2", "https://PAPER-API.alpaca.markets"]
)
def test_the_paper_url_is_accepted(url: str) -> None:
    assert validate_paper_url(url) == PAPER_BASE


@pytest.mark.parametrize(
    "key", ["AKLIVE0000000000", "CKBROKER00000000", "", "pk123456789", "PK", "xPKABC12345678"]
)
def test_live_or_odd_key_shapes_are_refused(key: str) -> None:
    with pytest.raises(PaperGuardError):
        validate_paper_key(key)
    with pytest.raises(PaperGuardError):
        AlpacaPaperBroker(key, SECRET, FakeAlpaca())


def test_environment_base_url_overrides_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("APCA_API_BASE_URL", "ALPACA_BASE_URL", "ALPACA_API_URL"):
        monkeypatch.setenv(name, "https://api.alpaca.markets")
    fake = FakeAlpaca()
    b = AlpacaPaperBroker(KEY, SECRET, fake)
    b.account()
    assert set(fake.hosts) == {"paper-api.alpaca.markets"}


def test_config_has_no_base_url_setting_and_no_keys() -> None:
    raw = load_config(ROOT / "config" / "yourtradinghelp.yaml").model_dump(mode="json")
    raw["paper"]["base_url"] = "https://api.alpaca.markets"
    with pytest.raises(ConfigError):
        parse_config(raw)
    raw["paper"].pop("base_url")
    raw["paper"]["api_key"] = "PKABC"
    with pytest.raises(ConfigError):  # keys never go into YAML
        parse_config(raw)


def test_no_live_trading_url_appears_in_the_code() -> None:
    src = (ROOT / "src" / "yourtradinghelp" / "paper").rglob("*.py")
    for f in src:
        text = f.read_text(encoding="utf-8")
        assert "//api.alpaca.markets" not in text, f


def test_with_no_keys_nothing_touches_the_network(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    def boom(*a: object, **k: object) -> None:
        calls.append(a)
        raise AssertionError("network call attempted")

    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    cfg = load_config(ROOT / "config" / "yourtradinghelp.yaml")
    assert build_broker(cfg, {}, None) is None
    assert build_broker(cfg, {"ALPACA_KEY_ID": "PKTEST000000000000"}, None) is None  # no secret
    assert calls == []
