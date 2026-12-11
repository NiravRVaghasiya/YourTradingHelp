from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from yourtradinghelp.core.config import (
    Config,
    ConfigError,
    load_config,
    load_instruments,
    parse_config,
)


def _raw(config_path: Path) -> dict[str, Any]:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def test_shipped_config_loads(config_path: Path) -> None:
    cfg = load_config(config_path)
    assert isinstance(cfg, Config)
    assert cfg.watchlist[0] == "SPY"
    assert cfg.data.finality_s.daily_and_4h == 1800
    assert cfg.backtest.reenter_after_stop is False  # D11
    assert cfg.backtest.apply_risk_overlay is True  # D1
    assert cfg.paper.enabled is False
    assert cfg.app.host == "127.0.0.1"


def test_hash_stable_and_sensitive(config_path: Path) -> None:
    a, b = load_config(config_path), load_config(config_path)
    assert a.hash() == b.hash()
    raw = _raw(config_path)
    raw["costs"]["fee_bps"] = 11
    assert parse_config(raw).hash() != a.hash()


def test_scan_delay_must_cover_finality(config_path: Path) -> None:
    raw = _raw(config_path)
    raw["schedule"]["scan_delay_min"] = 10  # 600 s < 1800 s finality
    with pytest.raises(ConfigError, match="scan_delay_min"):
        parse_config(raw)


def test_secret_literals_refused(config_path: Path) -> None:
    raw = _raw(config_path)
    raw["llm"]["providers"][0]["api_key"] = "sk-not-a-real-key"
    with pytest.raises(ConfigError, match="secrets must not be written"):
        parse_config(raw)
    # a *_env reference to a variable name is allowed
    raw = _raw(config_path)
    raw["llm"]["providers"][0]["key_env"] = "GEMINI_API_KEY"
    parse_config(raw)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("backtest", "validation_fraction"), 1.5),
        (("data", "primary"), "bloomberg"),
        (("paper", "broker"), "alpaca_live"),
        (("schedule", "timezone"), "Mars/Base"),
        (("sessions", "tokyo", "open"), "9am"),
        (("app", "host"), "0.0.0.0"),
        (("costs", "fee_bps"), -1),
    ],
)
def test_invalid_values_rejected(config_path: Path, path: tuple[str, ...], value: object) -> None:
    raw = _raw(config_path)
    node = raw
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    with pytest.raises(ConfigError):
        parse_config(raw)


def test_unknown_key_rejected(config_path: Path) -> None:
    raw = _raw(config_path)
    raw["backtest"]["bogus"] = 1
    with pytest.raises(ConfigError):
        parse_config(raw)


def test_hosted_may_bind_non_loopback(config_path: Path) -> None:
    raw = _raw(config_path)
    raw["app"].update(mode="hosted", host="0.0.0.0")
    assert parse_config(raw).app.host == "0.0.0.0"


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.yaml")


def test_instruments(project_root: Path) -> None:
    inst = load_instruments(project_root / "config" / "instruments.yaml")
    assert inst["SPY"].calendar == "xnys"
    assert inst["BTC-USD"].asset_class == "crypto"
    assert inst["EURUSD"].pip_size == 0.0001
