"""Cost models (spec 6.5).

Every model has the same interface, so the engine never knows which market it runs on:
`buy_price` / `sell_price` (slippage and half the spread move the fill against the trader),
`fee(notional)` and `holding_cost(ts, close_ts, qty, price)`, the cash charged for a long
position held across the bar `(ts, close_ts]` (positive = cost, negative = credit).

  equity           fee_bps + slippage_bps per side
  equity_intraday  fee + half the spread + slippage (higher default slippage than daily)
  fx, fx_intraday  half the spread + slippage in pips; swap (pips per night) for each 17:00 New
                   York rollover Monday to Friday a position is held across, tripled on Wednesday
  cfd              half the spread + optional conversion fee (`fx_bps`); financing (annual rate on
                   notional) for each calendar day held: a Friday rollover covers 3 days
  crypto(_intraday) taker fee + slippage; a perpetual pays `funding_8h` of notional at 00:00,
                   08:00 and 16:00 UTC
  futures          unsupported until a contract-level adapter exists (spec, DECIDED)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, time, timedelta
from typing import TYPE_CHECKING

from yourtradinghelp.core.clock import NY

if TYPE_CHECKING:
    from yourtradinghelp.core.config import CostsCfg, Instrument

_ROLL = time(17, 0)
FUNDING_HOURS = (0, 8, 16)


def rollovers(ts: datetime, close_ts: datetime) -> list[datetime]:
    """17:00 New York instants Monday to Friday inside `(ts, close_ts]` (DST aware)."""
    out: list[datetime] = []
    d = ts.astimezone(NY).date() - timedelta(days=1)
    end = close_ts.astimezone(NY).date()
    while d <= end:
        if d.weekday() < 5:
            r = datetime.combine(d, _ROLL, tzinfo=NY).astimezone(UTC)
            if ts < r <= close_ts:
                out.append(r)
        d += timedelta(days=1)
    return out


def funding_instants(ts: datetime, close_ts: datetime) -> list[datetime]:
    """Perpetual funding instants (every 8 h from 00:00 UTC) inside `(ts, close_ts]`."""
    out: list[datetime] = []
    d = ts.astimezone(UTC).date()
    while datetime.combine(d, time(0), tzinfo=UTC) <= close_ts:
        for h in FUNDING_HOURS:
            f = datetime.combine(d, time(h), tzinfo=UTC)
            if ts < f <= close_ts:
                out.append(f)
        d += timedelta(days=1)
    return out


@dataclass(frozen=True)
class EquityCosts:
    fee_bps: float
    slippage_bps: float
    name: str = "equity"
    # annual borrow of a short stock or ETF (spec 6.6.1); keyword-only so positional use is stable
    borrow_bps: float = field(default=0.0, kw_only=True)

    @property
    def fee_rate(self) -> float:
        return self.fee_bps / 1e4

    @property
    def slip(self) -> float:
        return self.slippage_bps / 1e4

    def buy_price(self, raw: float) -> float:
        return raw * (1.0 + self.slip)

    def sell_price(self, raw: float) -> float:
        return raw * (1.0 - self.slip)

    def fee(self, notional: float) -> float:
        return abs(notional) * self.fee_rate

    def holding_cost(
        self,
        ts: datetime,
        close_ts: datetime,
        qty: float,
        price: float,
        side: int = 1,
        bar_days: float = 0.0,
    ) -> float:
        if side < 0 and self.borrow_bps > 0:
            return qty * price * self.borrow_bps / 1e4 / 365.0 * bar_days
        return 0.0

    @property
    def has_holding_cost(self) -> bool:
        return False

    @property
    def has_short_cost(self) -> bool:
        """True when a short pays something a long does not (borrow, swap, financing)."""
        return self.has_holding_cost or self.borrow_bps > 0

    def short_carry_annual(self, price: float) -> float:
        """Annual cost of holding a short as a fraction of notional (>= 0), for sizing."""
        return self.borrow_bps / 1e4

    def describe(self) -> dict[str, object]:
        d: dict[str, object] = {
            "model": self.name, "fee_bps": self.fee_bps, "slippage_bps": self.slippage_bps,
        }  # fmt: skip
        if self.borrow_bps:
            d["borrow_bps"] = self.borrow_bps
        return d


@dataclass(frozen=True)
class SpreadCosts(EquityCosts):
    """Equity-style fee and slippage plus half a fixed spread (price units) on each side."""

    spread: float = 0.0

    def buy_price(self, raw: float) -> float:
        return raw * (1.0 + self.slip) + self.spread / 2.0

    def sell_price(self, raw: float) -> float:
        return raw * (1.0 - self.slip) - self.spread / 2.0

    def describe(self) -> dict[str, object]:
        return super().describe() | {"spread": self.spread}


@dataclass(frozen=True)
class FxCosts(SpreadCosts):
    """Spread and slippage (pips) in the price; swap in cash per rollover held."""

    pip_size: float = 0.0001
    swap_long: float = 0.0  # pips per night per unit; negative = paid by a long
    swap_short: float = field(default=0.0, kw_only=True)  # the same for a short

    def holding_cost(
        self,
        ts: datetime,
        close_ts: datetime,
        qty: float,
        price: float,
        side: int = 1,
        bar_days: float = 0.0,
    ) -> float:
        swap = self.swap_long if side > 0 else self.swap_short
        total = 0.0
        for r in rollovers(ts, close_ts):
            weight = 3.0 if r.astimezone(NY).weekday() == 2 else 1.0  # Wednesday triple
            total += -swap * self.pip_size * qty * weight
        return total

    @property
    def has_holding_cost(self) -> bool:
        return self.swap_long != 0.0

    @property
    def has_short_cost(self) -> bool:
        return self.swap_short != 0.0 or self.swap_long != 0.0

    def short_carry_annual(self, price: float) -> float:
        return max(0.0, -self.swap_short * self.pip_size * 365.0 / price) if price > 0 else 0.0

    def describe(self) -> dict[str, object]:
        return super().describe() | {
            "pip_size": self.pip_size, "swap_long": self.swap_long, "swap_short": self.swap_short,
        }  # fmt: skip


@dataclass(frozen=True)
class CfdCosts(SpreadCosts):
    financing: float = 0.0  # annual rate on notional, charged on longs and (conservatively) shorts

    def short_carry_annual(self, price: float) -> float:
        return self.financing

    def holding_cost(
        self,
        ts: datetime,
        close_ts: datetime,
        qty: float,
        price: float,
        side: int = 1,
        bar_days: float = 0.0,
    ) -> float:
        total = 0.0
        for r in rollovers(ts, close_ts):
            days = 3.0 if r.astimezone(NY).weekday() == 4 else 1.0  # Friday covers the weekend
            total += qty * price * self.financing / 365.0 * days
        return total

    @property
    def has_holding_cost(self) -> bool:
        return self.financing != 0.0

    def describe(self) -> dict[str, object]:
        return super().describe() | {"financing": self.financing}


@dataclass(frozen=True)
class CryptoCosts(SpreadCosts):
    perpetual: bool = False
    funding_8h: float = 0.0  # fraction of notional per interval, positive = longs pay
    # a short on a non-perpetual crypto instrument is a margin borrow at this annual rate
    short_borrow_annual: float = field(default=0.0, kw_only=True)

    def holding_cost(
        self,
        ts: datetime,
        close_ts: datetime,
        qty: float,
        price: float,
        side: int = 1,
        bar_days: float = 0.0,
    ) -> float:
        if side < 0:
            if not self.perpetual:
                return qty * price * self.short_borrow_annual / 365.0 * bar_days
            # a short never books a funding credit: it pays only when funding is negative
            rate = max(-self.funding_8h, 0.0)
            return qty * price * rate * len(funding_instants(ts, close_ts))
        if not self.perpetual:
            return 0.0
        return qty * price * self.funding_8h * len(funding_instants(ts, close_ts))

    @property
    def has_holding_cost(self) -> bool:
        return self.perpetual and self.funding_8h != 0.0

    @property
    def has_short_cost(self) -> bool:
        return self.short_borrow_annual > 0 or (self.perpetual and self.funding_8h < 0)

    def short_carry_annual(self, price: float) -> float:
        if self.perpetual:
            return max(-self.funding_8h, 0.0) * 3 * 365.0
        return self.short_borrow_annual

    def describe(self) -> dict[str, object]:
        return super().describe() | {"perpetual": self.perpetual, "funding_8h": self.funding_8h}


CostModel = EquityCosts  # the common interface; the other models extend it


def get_cost_model(
    name: str,
    cfg: CostsCfg,
    instrument: Instrument | None = None,
    *,
    symbol: str = "",
    shorts: dict[str, object] | None = None,
) -> CostModel:
    """Build the model for a profile's `cost_model` and one instrument (`instruments.yaml`)."""
    if name == "futures":
        raise NotImplementedError(
            "futures costs are unsupported until a contract-level data adapter exists (spec 6.5)"
        )
    if cfg.slippage_model != "fixed":
        raise NotImplementedError(
            "slippage_model 'estimated' needs the Corwin-Schultz spread (not built yet)"
        )
    spread = instrument.spread if instrument and instrument.spread is not None else 0.0
    sh = shorts or {}
    borrow = (
        instrument.borrow_bps_annual
        if instrument and instrument.borrow_bps_annual is not None
        else float(sh.get("borrow_bps_annual", 0.0))  # type: ignore[arg-type]
    )
    htb = sh.get("hard_to_borrow") or []
    if isinstance(htb, dict) and htb.get(symbol) is not None:
        borrow = float(htb[symbol])  # a higher rate for a hard-to-borrow name
    if name == "equity":
        return EquityCosts(cfg.fee_bps, cfg.slippage_bps, borrow_bps=borrow)
    if name == "equity_intraday":
        return SpreadCosts(
            cfg.fee_bps, cfg.intraday_slippage_bps, "equity_intraday", spread, borrow_bps=borrow
        )
    if name in ("fx", "fx_intraday"):
        pip = (
            instrument.pip_size
            if instrument and instrument.pip_size
            else (0.01 if symbol.endswith("JPY") else 0.0001)
        )
        spr = spread or cfg.fx_spread_pips * pip
        slip_bps = 0.0
        # slippage in pips is added to the half spread, so it needs no bps term
        return FxCosts(
            0.0, slip_bps, name, spr + 2.0 * cfg.fx_slippage_pips * pip, pip,
            instrument.swap_long if instrument and instrument.swap_long is not None else 0.0,
            swap_short=(
                instrument.swap_short if instrument and instrument.swap_short is not None else 0.0
            ),
        )  # fmt: skip
    if name == "cfd":
        fin = instrument.financing if instrument and instrument.financing is not None else 0.0
        return CfdCosts(cfg.fx_bps, cfg.slippage_bps, "cfd", spread, fin)
    if name in ("crypto", "crypto_intraday"):
        taker = (
            instrument.taker_bps if instrument and instrument.taker_bps is not None else cfg.fee_bps
        )
        slip = cfg.intraday_slippage_bps if name == "crypto_intraday" else cfg.slippage_bps
        return CryptoCosts(
            taker, slip, name, spread,
            bool(instrument and instrument.perpetual), instrument.funding_8h if instrument else 0.0,
            short_borrow_annual=float(sh.get("margin_borrow_bps_annual", 1000.0)) / 1e4,  # type: ignore[arg-type]
        )  # fmt: skip
    raise ValueError(f"unknown cost model {name!r}")
