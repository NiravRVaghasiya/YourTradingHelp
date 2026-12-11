"""Build the paper broker for a config (spec 6.10) and the database-free kill (spec 8.1)."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from yourtradinghelp.backtest.costs import get_cost_model
from yourtradinghelp.paper.alpaca_paper import HttpTransport, build_broker
from yourtradinghelp.paper.local_broker import LocalBroker
from yourtradinghelp.paper.state import write_kill_flag
from yourtradinghelp.paper.types import Broker, PaperGuardError

LEDGER = "paper_local_broker.json"


def _profile_of(profiles: dict[str, Any], symbol: str) -> Any:
    for p in profiles.values():
        if symbol in (p.watchlist or []):
            return p
    return next(iter(profiles.values()))


def make_local_broker(
    cfg: Any, profiles: dict[str, Any], instruments: dict[str, Any], data_dir: Path,
    store: Any | None = None,
) -> LocalBroker:  # fmt: skip
    """The local simulator. `store` supplies the next bar's open for fills; without it (the
    database-free kill) the broker can only flatten at its stored marks."""
    cache: dict[str, Any] = {}

    def cost_of(symbol: str) -> Any:
        if symbol not in cache:
            p = _profile_of(profiles, symbol)
            cache[symbol] = get_cost_model(
                p.cost_model, cfg.costs, instruments.get(symbol), symbol=symbol, shorts=cfg.shorts
            )
        return cache[symbol]

    def open_px(symbol: str, not_before: datetime) -> tuple[datetime, float] | None:
        if store is None:
            return None
        p = _profile_of(profiles, symbol)
        b = store.read_bars(symbol, p.timeframe, final_only=True)
        b = b[b.index >= pd.Timestamp(not_before)]
        if b.empty:
            return None
        return b.index[0].to_pydatetime(), float(b["open"].iloc[0])

    return LocalBroker(Path(data_dir) / LEDGER, open_px=open_px, cost_of=cost_of)


def make_broker(
    cfg: Any, profiles: dict[str, Any], instruments: dict[str, Any], data_dir: Path,
    store: Any | None = None, *, env: dict[str, str] | None = None,
    transport: HttpTransport | None = None,
) -> Broker | None:  # fmt: skip
    """The configured broker, or None when `alpaca_paper` is chosen and no keys are set (then
    nothing is built and no network is touched)."""
    if cfg.paper.broker == "local":
        return make_local_broker(cfg, profiles, instruments, data_dir, store)
    if cfg.paper.broker == "alpaca_paper":
        return build_broker(cfg, dict(os.environ) if env is None else env, transport)
    raise PaperGuardError(f"unknown paper broker {cfg.paper.broker!r}")


def kill_without_database(
    cfg: Any, profiles: dict[str, Any], instruments: dict[str, Any], data_dir: Path, reason: str,
    *, env: dict[str, str] | None = None, transport: HttpTransport | None = None,
    attempts: int = 5, sleep: Any = None,
) -> dict[str, Any]:  # fmt: skip
    """`yth paper kill` steps 1 and 2 (spec 8.1): write `kill.flag`, then cancel and flatten
    at the broker with keys from the environment. Never opens DuckDB. Step 3 (recording
    `paper_state`) happens at the next engine start from the flag."""
    import time

    from yourtradinghelp.paper.types import BrokerError

    write_kill_flag(data_dir, reason, cfg.paper.broker)
    broker = make_broker(cfg, profiles, instruments, data_dir, None, env=env, transport=transport)
    if broker is None:
        return {"flag": True, "flattened": False, "note": "no broker keys: nothing to flatten"}
    last = ""
    for i in range(attempts):
        try:
            n = broker.flatten_all()
            return {"flag": True, "flattened": True, "closed": n}
        except BrokerError as e:
            last = str(e)
            if i + 1 < attempts:
                (sleep or time.sleep)(min(2.0**i, 60.0))
    return {"flag": True, "flattened": False, "note": f"broker unreachable: {last}"}
