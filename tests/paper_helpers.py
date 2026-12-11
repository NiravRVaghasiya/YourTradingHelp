"""Shared set-up for paper-trading tests: a store with synthetic bars, a paper-enabled config,
and hand-made scans and portfolio plans (so engine tests do not need a full scan)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from yourtradinghelp.core.config import Config, load_config, load_instruments
from yourtradinghelp.core.ids import canonical_json, scan_id
from yourtradinghelp.data.fetch import fetch_symbol
from yourtradinghelp.data.store import Store, naive_utc
from yourtradinghelp.data.synthetic import SyntheticAdapter, default_calendar
from yourtradinghelp.paper.engine import PaperEngine
from yourtradinghelp.paper.factory import make_local_broker
from yourtradinghelp.profiles.loader import load_profiles

ROOT = Path(__file__).resolve().parents[1]
SYMS = ["SPY", "AAPL", "NVDA", "MSFT"]
PID = "swing_equity"


def paper_cfg(cfg: Config, **limits: Any) -> Config:
    p = cfg.paper.model_copy(
        update={
            "enabled": True,
            "profiles": [PID],
            "broker": "local",
            "limits": cfg.paper.limits.model_copy(update=limits),
        }
    )
    return cfg.model_copy(update={"paper": p})


def make_world(
    tmp: Path, **limits: Any
) -> tuple[Store, Config, dict[str, Any], dict[str, Any], Path]:
    cfg0 = load_config(ROOT / "config" / "yourtradinghelp.yaml")
    inst = load_instruments(ROOT / "config" / "instruments.yaml")
    profiles = load_profiles(ROOT / "config" / "profiles.yaml")
    profiles[PID] = profiles[PID].model_copy(update={"paper_enabled": True, "watchlist": SYMS})
    cfg = paper_cfg(cfg0, **limits)
    cfg = cfg.model_copy(
        update={"data": cfg.data.model_copy(update={"primary": "synthetic", "fallback": None})}
    )
    st = Store.open(tmp / "data")
    st.upsert_instruments(inst.values())
    ad = SyntheticAdapter(calendar_of=lambda s: default_calendar(s))
    for s in SYMS:
        fetch_symbol(st, ad, s, cfg=cfg.data, calendar=default_calendar(s), now=datetime.now(UTC))
    return st, cfg, profiles, inst, tmp / "data"


def sessions(st: Store, n: int) -> list[datetime]:
    """Close instants of the last `n` daily bars of SPY."""
    b = st.read_bars("SPY", "1d", final_only=True)
    return [t.to_pydatetime() for t in b["close_ts"].iloc[-n:]]


def put_plan(st: Store, close: datetime, weights: dict[str, float], pid: str = PID) -> str:
    """A finished scan and its portfolio plan, made by hand."""
    sid = scan_id(pid, close)
    st.upsert_scan(sid, pid, close, status="done", symbols=",".join(SYMS))
    st.execute("DELETE FROM portfolio_plans WHERE profile_id=? AND scan_id=?", [pid, sid])
    st.execute(
        "INSERT INTO portfolio_plans VALUES (?,?,?,?,?,?,?,?,?)",
        [pid, sid, naive_utc(close), canonical_json(weights), "[]", 0.12, 0.1,
         sum(abs(v) for v in weights.values()), sum(weights.values())],
    )  # fmt: skip
    return sid


def make_engine(
    st: Store, cfg: Config, profiles: dict[str, Any], inst: dict[str, Any], data_dir: Path,
    broker: Any = None, **kw: Any,
) -> PaperEngine:  # fmt: skip
    br = broker or make_local_broker(cfg, profiles, inst, data_dir, st)
    msgs: list[str] = []
    eng = PaperEngine(
        st, cfg, profiles, br, data_dir, notify=msgs.append, sleep=lambda _s: None, **kw
    )
    eng.msgs = msgs  # type: ignore[attr-defined]
    return eng


def after(close: datetime, minutes: int = 31) -> datetime:
    return close + timedelta(minutes=minutes)
