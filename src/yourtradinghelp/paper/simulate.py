"""A simulated paper-trading week on stored (demo) bars: the spec's Week 9 exit criterion.

For each of the last `days` sessions: scan at close + scan delay (`run_pipeline`, which also
writes the portfolio plan), turn the plan into orders on the paper broker, let the next bar's
open fill them, and reconcile. The decision time of every step is the simulated clock, so no
step sees a bar that had not closed.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from yourtradinghelp.paper.engine import PaperEngine
from yourtradinghelp.pipeline import run_pipeline


def simulate_week(
    st: Any, cfg: Any, profile: Any, eng: PaperEngine, *, days: int = 5, symbols: list[str] | None = None
) -> list[dict[str, Any]]:  # fmt: skip
    syms = symbols or profile.watchlist
    ref = st.read_bars(syms[0], profile.timeframe, final_only=True)
    closes = [t.to_pydatetime() for t in ref["close_ts"].iloc[-(days + 1) :]]
    delay = timedelta(minutes=cfg.schedule.scan_delay_min + 1)
    eng.start(closes[0] + delay)
    rows: list[dict[str, Any]] = []
    for i in range(days):
        c = closes[i]
        now = c + delay
        res = run_pipeline(st, cfg, profile, symbols=syms, now=now, explain=False)
        out = eng.after_scan(profile.id, res.scan.scan_id, now)
        nxt = closes[i + 1] + delay  # the next session: its open has passed, the orders fill
        mism = eng.sync(nxt)
        st_ = eng.status(nxt)
        rows.append(
            {
                "day": i + 1, "scan_close": c.date().isoformat(), "scan_id": res.scan.scan_id,
                "orders": out.get("orders", out.get("sent", 0)), "sent": out.get("sent", 0),
                "skipped": out.get("skipped"), "mismatches": len(mism),
                "equity": (st_["account"] or {}).get("equity"), "tripped": st_["tripped"],
                "positions": len(eng.engine_positions()),
            }
        )  # fmt: skip
    return rows
