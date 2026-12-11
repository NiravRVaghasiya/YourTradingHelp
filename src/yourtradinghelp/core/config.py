"""Configuration loader and validation (spec section 9).

Secrets never live in YAML: a literal value under a key that looks like a secret is refused
(`key_env` style references to an environment variable name are fine).
"""

from __future__ import annotations

import ipaddress
import os
import re
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from yourtradinghelp.core.enums import AssetClass, Calendar
from yourtradinghelp.core.ids import config_hash


class ConfigError(ValueError):
    """Raised for any invalid or unsafe configuration."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Loose(BaseModel):
    """Sections whose detail belongs to later weeks: known keys are typed, extras kept."""

    model_config = ConfigDict(extra="allow")


class ProfilesSel(_Strict):
    active: list[str]


class Finality(_Strict):
    daily_and_4h: int = Field(1800, ge=0)
    intraday: int = Field(60, ge=0)


DataSource = Literal["yahoo", "stooq", "synthetic", "ccxt", "dukascopy", "alpaca"]


class DataCfg(_Strict):
    primary: DataSource = "yahoo"
    # no default fallback: stooq answers automated downloads with a bot check (D164, D167)
    fallback: DataSource | None = None
    use_adjusted: bool = True
    auto_fetch: bool = True  # every scan first downloads missing bars, so no CLI step is needed
    history_years: int = Field(10, ge=1)
    latency_s: int = Field(5, ge=0)
    finality_s: Finality = Finality()
    intraday: dict[str, str] = {}
    calendars: str = "exchange_calendars"
    # provider history limits in days per bar size (spec 6.2.8: limits come from config)
    intraday_history_days: dict[str, int] = {
        "1m": 30,
        "5m": 60,
        "15m": 60,
        "30m": 60,
        "1h": 730,
        "4h": 730,
    }


class SessionCfg(_Strict):
    tz: str
    open: str
    close: str

    @field_validator("tz")
    @classmethod
    def _tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as e:
            raise ValueError(f"unknown timezone {v!r}") from e
        return v

    @field_validator("open", "close")
    @classmethod
    def _hhmm(cls, v: str) -> str:
        if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", v):
            raise ValueError(f"expected HH:MM, got {v!r}")
        return v


class IndicatorsCfg(_Strict):
    packs: list[str]
    normalize_default: Literal["raw", "atr", "pct_rank", "zscore"] = "pct_rank"
    dedupe: bool = True
    redundancy_threshold: float = Field(0.85, gt=0, le=1)


class CostsCfg(_Strict):
    fee_bps: float = Field(10, ge=0)
    slippage_bps: float = Field(5, ge=0)
    fx_bps: float = Field(0, ge=0)
    slippage_model: Literal["fixed", "estimated"] = "fixed"
    intraday_slippage_bps: float = Field(8, ge=0)  # spec 6.5: higher than the daily default
    fx_spread_pips: float = Field(1.0, ge=0)  # used when instruments.yaml has no spread
    fx_slippage_pips: float = Field(0.2, ge=0)


class StatsCfg(_Strict):
    bootstrap_n: int = Field(2000, ge=1)
    block: int = Field(20, ge=1)
    pbo_blocks: int = Field(16, ge=2)
    dsr_min: float = Field(0.95, ge=0, le=1)
    pbo_max: float = Field(0.5, ge=0, le=1)


class BacktestCfg(_Strict):
    train_window: str = "expanding"
    min_train_bars: int = Field(504, ge=1)
    test_block: int = Field(21, ge=1)
    validation_fraction: float = Field(0.6, gt=0, lt=1)
    skip_open_bars: int = Field(1, ge=0)
    apply_risk_overlay: bool = True
    reenter_after_stop: bool = False
    allow_short: bool = False
    risk_free: Literal["zero", "fred_dtb3"] = "zero"
    stats: StatsCfg = StatsCfg()


class RiskCfg(_Strict):
    risk_per_trade: float = Field(0.01, gt=0, le=1)
    k_stop: float = Field(2, gt=0)
    k_target: float = Field(3, gt=0)
    max_position_pct: float = Field(0.20, gt=0, le=1)
    high_vol_scale: float = Field(0.5, gt=0, le=1)
    min_plan_confidence: float = Field(0.3, ge=0, le=1)


class PortfolioCfg(_Loose):
    allocation: Literal["equal", "inverse_vol", "risk_parity"] = "risk_parity"
    target_vol: float = Field(0.12, gt=0)
    max_gross: float = Field(1.0, gt=0)
    max_net: float = Field(1.0, gt=0)


class PaperLimits(_Strict):
    max_orders_per_day: int = Field(50, ge=0)
    max_daily_loss: float = Field(0.03, ge=0, le=1)
    max_open_positions: int = Field(15, ge=0)
    max_broker_errors: int = Field(3, ge=0)


class PaperCfg(_Strict):
    enabled: bool = False
    broker: Literal["local", "alpaca_paper"] = "local"
    profiles: list[str] = []
    limits: PaperLimits = PaperLimits()
    order_type: Literal["market_on_open"] = "market_on_open"


class LlmProviderCfg(_Loose):
    id: str
    preset: str
    base_url: str | None = None
    key_env: str | None = None
    deployment: str | None = None  # azure: per-deployment name
    api_version: str | None = None  # azure


class LlmBudget(_Strict):
    monthly_cap: float = Field(100, ge=0)
    currency: str = "PLN"
    usd_rate: float = Field(4.0, gt=0)
    on_cap: Literal["local_then_template", "template"] = "local_then_template"


class LlmBreaker(_Strict):
    failures: int = Field(5, ge=1)
    window_s: float = Field(120, gt=0)
    cooldown_s: float = Field(600, gt=0)


class LlmCfg(_Loose):
    backend: Literal["native", "litellm"] = "native"
    local_only: bool = False
    allowed_providers: list[str] = []
    providers: list[LlmProviderCfg] = []
    aliases: dict[str, list[str]] = {}
    agents: dict[str, str] = {}
    limits: dict[str, dict[str, float]] = {}
    budget: LlmBudget = LlmBudget()
    timeouts: dict[str, float] = {"request_s": 30}
    circuit_breaker: LlmBreaker = LlmBreaker()
    temperature: float = Field(0, ge=0, le=2)
    router: Literal["rules", "llm"] = "rules"
    enabled_agents: list[str] = [
        "orchestrator", "analyst", "risk", "critic", "brief", "news", "macro", "auditor",
        "stocks", "fx", "crypto", "commodities",
    ]  # fmt: skip
    max_briefs_per_scan: int = Field(10, ge=0)
    max_briefs_per_day: int = Field(60, ge=0)
    profile_brief_share: str | dict[str, float] = "equal"


class ScheduleCfg(_Strict):
    scan_time: str | None = None
    scan_delay_min: int = Field(30, ge=0)
    timezone: str = "Europe/Warsaw"

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as e:
            raise ValueError(f"unknown timezone {v!r}") from e
        return v

    @field_validator("scan_time")
    @classmethod
    def _hhmm(cls, v: str | None) -> str | None:
        if v is not None and not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", v):
            raise ValueError(f"expected HH:MM, got {v!r}")
        return v


class AppCfg(_Loose):
    mode: Literal["local", "desktop", "hosted"] = "local"
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)
    open_browser: bool = True
    domain: str | None = None  # hosted: https://your-domain (the only allowed Origin)
    cors_origins: list[str] = []  # desktop: the WebView origins (spec 8.4)
    auth: dict[str, Any] = {}  # hosted: totp, session_hours, max_login_attempts
    trust_proxy: bool = False  # hosted behind Caddy: read the client address from X-Forwarded-For

    @model_validator(mode="after")
    def _bind(self) -> AppCfg:
        # Local and desktop bind to loopback only (spec section 10, Security).
        if self.mode != "hosted":
            try:
                loopback = ipaddress.ip_address(self.host).is_loopback
            except ValueError:
                loopback = self.host == "localhost"
            if not loopback:
                raise ValueError(f"app.host must be loopback in {self.mode} mode")
        return self


class Config(_Strict):
    watchlist: list[str]
    profiles: ProfilesSel
    data: DataCfg = DataCfg()
    context: dict[str, Any] = {}
    sessions: dict[str, SessionCfg] = {}
    indicators: IndicatorsCfg
    costs: CostsCfg = CostsCfg()
    backtest: BacktestCfg = BacktestCfg()
    ensemble: dict[str, Any] = {}
    regime: dict[str, Any] = {}
    risk: RiskCfg = RiskCfg()
    shorts: dict[str, Any] = {}
    portfolio: PortfolioCfg = PortfolioCfg()
    pairs: dict[str, Any] = {}
    forecast: dict[str, Any] = {}
    paper: PaperCfg = PaperCfg()
    llm: LlmCfg = LlmCfg()
    news: dict[str, Any] = {}
    xtb: dict[str, Any] = {}
    alerts: dict[str, Any] = {}
    schedule: ScheduleCfg = ScheduleCfg()
    app: AppCfg = AppCfg()

    @field_validator("watchlist")
    @classmethod
    def _watch(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("watchlist must not be empty")
        if len(set(v)) != len(v):
            raise ValueError("watchlist has duplicate symbols")
        return v

    @model_validator(mode="after")
    def _cross(self) -> Config:
        # spec 6.1: scan_delay_min * 60 must be at least finality_s.daily_and_4h
        if self.schedule.scan_delay_min * 60 < self.data.finality_s.daily_and_4h:
            raise ValueError(
                "schedule.scan_delay_min*60 must be >= data.finality_s.daily_and_4h "
                f"({self.schedule.scan_delay_min * 60} < {self.data.finality_s.daily_and_4h})"
            )
        return self

    def hash(self) -> str:
        """Hash of the effective config, stored with every run (spec section 10)."""
        return config_hash(self.model_dump(mode="json"))


_SECRET_KEY = re.compile(r"(api_?key|secret|token|password|passwd|webhook)$", re.I)


def _find_secrets(node: Any, path: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(node, dict):
        for k, v in node.items():
            p = f"{path}.{k}" if path else str(k)
            key = str(k)
            if (
                _SECRET_KEY.search(key)
                and not key.endswith("_env")
                and isinstance(v, str)
                and v.strip()
            ):
                hits.append(p)
            hits.extend(_find_secrets(v, p))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            hits.extend(_find_secrets(v, f"{path}[{i}]"))
    return hits


def parse_config(raw: dict[str, Any]) -> Config:
    secrets = _find_secrets(raw)
    if secrets:
        raise ConfigError(
            "secrets must not be written to YAML (use environment variables): " + ", ".join(secrets)
        )
    try:
        return Config.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(str(e)) from e


def load_config(path: str | Path | None = None) -> Config:
    p = Path(path or os.environ.get("YOURTRADINGHELP_CONFIG") or "config/yourtradinghelp.yaml")
    if not p.is_file():
        raise ConfigError(f"config file not found: {p}")
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {p}: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"{p}: top level must be a mapping")
    return parse_config(raw)


def resolve_data_dir(config_path: str | Path | None = None) -> Path:
    """`YOURTRADINGHELP_DATA_DIR`, else `<project root>/data` (the parent of `config/`)."""
    env = os.environ.get("YOURTRADINGHELP_DATA_DIR")
    if env:
        return Path(env)
    p = Path(config_path or "config/yourtradinghelp.yaml").resolve()
    return p.parent.parent / "data"


class Instrument(_Strict):
    symbol: str
    asset_class: AssetClass
    calendar: Calendar
    tick_size: float | None = None
    pip_size: float | None = None
    contract_size: float = 1.0
    spread: float | None = None
    swap_long: float | None = None
    swap_short: float | None = None
    financing: float | None = None
    currency: str = "USD"
    maker_bps: float | None = None
    taker_bps: float | None = None
    perpetual: bool = False
    funding_8h: float = 0.0
    borrow_bps_annual: float | None = None


def load_instruments(path: str | Path) -> dict[str, Instrument]:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"instruments file not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    try:
        items = [Instrument.model_validate(r) for r in raw.get("instruments", [])]
    except ValidationError as e:
        raise ConfigError(str(e)) from e
    out = {i.symbol: i for i in items}
    if len(out) != len(items):
        raise ConfigError("instruments.yaml has duplicate symbols")
    return out
