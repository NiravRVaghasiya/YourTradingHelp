"""Trading profile (spec 6.9): everything that changes with trading style and market."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from yourtradinghelp.core.enums import TIMEFRAMES, AssetClass, Style, Timeframe

SESSION_TO_CALENDAR = {
    "XNYS": "xnys",
    "fx_24x5": "fx",
    "crypto_24x7": "crypto",
    "cme_globex": "cme_globex",
}
COST_MODELS = (
    "equity", "equity_intraday", "fx", "fx_intraday", "cfd", "crypto", "crypto_intraday", "futures",
)  # fmt: skip
CALENDAR_OF_CLASS = {
    "equity": {"xnys"},
    "etf_index": {"xnys"},
    "fx": {"fx"},
    "crypto": {"crypto"},
    "commodity": {"cme_globex", "xnys"},
}
SHORT_NATIVE = {"fx", "crypto", "commodity"}  # spec 6.6.1: shorting is native for these
PERIODS = {"equity": 252, "etf_index": 252, "commodity": 252, "fx": 260, "crypto": 365}
COST_OF_CLASS = {
    "equity": "equity",
    "etf_index": "equity",
    "fx": "fx",
    "crypto": "crypto",
    "commodity": "cfd",
}


def for_instrument(profile: Profile, inst: Any) -> Profile:
    """The profile as it applies to one symbol (D168): a symbol of another market (BTC-USD under a
    stock profile) keeps the profile's strategies and bars but uses its own market's days per
    year and cost model, so CAGR, Sharpe and costs are not computed as if it were a stock."""
    if inst is None or COST_OF_CLASS[inst.asset_class] == COST_OF_CLASS[profile.asset_class]:
        return profile
    cost = COST_OF_CLASS[inst.asset_class]
    if profile.cost_model.endswith("_intraday") and cost != "cfd":
        cost += "_intraday"
    return profile.model_copy(
        update={"periods_per_year": PERIODS[inst.asset_class], "cost_model": cost}
    )


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    style: Style
    asset_class: AssetClass
    timeframe: Timeframe
    htf: list[Timeframe] = []
    session: str
    indicator_packs: list[str] = []
    strategies: list[str] = []
    param_overrides: dict[str, dict[str, object]] = {}
    cost_model: str
    eod_flat: bool = False
    periods_per_year: int = Field(252, ge=1)
    watchlist: list[str] = []
    allow_short: bool = False
    risk_per_trade: float | None = None
    skip_open_bars: int | None = None
    allocation: str | None = None
    scan_delay_min: int | None = None
    paper_enabled: bool = False

    @model_validator(mode="before")
    @classmethod
    def _defaults(cls, data: Any) -> Any:
        """Spec 6.9 defaults: shorting on for FX, CFD and crypto; 0.5% risk and `eod_flat`
        reading for day profiles is left to the file (explicit keys always win)."""
        if isinstance(data, dict):
            d = dict(data)
            if "allow_short" not in d and d.get("asset_class") in SHORT_NATIVE:
                d["allow_short"] = True
            if "periods_per_year" not in d and d.get("asset_class") in PERIODS:
                d["periods_per_year"] = PERIODS[d["asset_class"]]
            if "risk_per_trade" not in d and d.get("style") in ("day", "scalp"):
                d["risk_per_trade"] = 0.005
            return d
        return data

    @model_validator(mode="after")
    def _check(self) -> Profile:
        if self.session not in SESSION_TO_CALENDAR:
            raise ValueError(
                f"unknown session {self.session!r}; known: {sorted(SESSION_TO_CALENDAR)}"
            )
        if self.calendar not in CALENDAR_OF_CLASS[self.asset_class]:
            raise ValueError(
                f"session {self.session!r} does not fit asset class {self.asset_class!r}"
            )
        if self.cost_model not in COST_MODELS:
            raise ValueError(f"unknown cost model {self.cost_model!r}; known: {COST_MODELS}")
        if self.timeframe == "4h" and self.calendar == "xnys":
            raise ValueError("no 4h bars for xnys by default (spec 6.2.6)")
        rank = TIMEFRAMES.index
        for h in self.htf:
            if rank(h) <= rank(self.timeframe):
                raise ValueError(f"htf {h!r} must be coarser than the timeframe {self.timeframe!r}")
        if self.eod_flat and self.timeframe in ("1d", "1w", "1M"):
            raise ValueError("eod_flat needs intraday bars")
        if self.cost_model.endswith("intraday") != (self.timeframe in INTRADAY_TF):
            if self.timeframe != "4h":  # 4h swing profiles use the daily-style models
                raise ValueError(
                    f"cost model {self.cost_model!r} does not fit timeframe {self.timeframe!r}"
                )
        return self

    @property
    def calendar(self) -> str:
        return SESSION_TO_CALENDAR[self.session]

    @property
    def intraday(self) -> bool:
        return self.timeframe in INTRADAY_TF


INTRADAY_TF = frozenset({"1m", "5m", "15m", "30m", "1h"})
