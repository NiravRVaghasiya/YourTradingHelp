"""Backtest every default profile on synthetic data (spec 12, day 35) and print a markdown table.

    python scripts/backtest_profiles.py [--out docs/week7_profiles_output.md]

Everything is offline: bars come from the `synthetic` adapter (random walks), and the context
series the market strategies read (rates, COT, funding, open interest, earnings dates) are
synthetic too, generated here and stored in a throw-away data folder. The numbers prove that each
profile runs end to end with its own bar size, session and cost model. They say NOTHING about
whether any strategy works on real markets.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tradeos.backtest.runner import NoDataError, run_symbol  # noqa: E402
from tradeos.core.config import Finality, load_config, load_instruments  # noqa: E402
from tradeos.data.context import store_series  # noqa: E402
from tradeos.data.ingest import normalize_bars  # noqa: E402
from tradeos.data.market_context import store_events  # noqa: E402
from tradeos.data.store import Store  # noqa: E402
from tradeos.data.synthetic import SyntheticAdapter  # noqa: E402
from tradeos.profiles.loader import load_profiles  # noqa: E402
from tradeos.strategies.registry import get_strategy  # noqa: E402

LATE = datetime(2030, 1, 1, tzinfo=UTC)
SPAN = {"1d": (date(2012, 1, 3), date(2024, 6, 28)), "4h": (date(2019, 1, 2), date(2024, 6, 28)),
        "15m": (date(2024, 1, 2), date(2024, 6, 28)), "5m": (date(2024, 4, 1), date(2024, 6, 28))}  # fmt: skip


def _series(ts: pd.DatetimeIndex, values: np.ndarray, lag: pd.Timedelta) -> pd.DataFrame:
    t = pd.DatetimeIndex(ts).tz_localize(None)
    return pd.DataFrame({"ts": t, "value": values, "published_at": t, "available_from": t + lag})


def seed_context(st: Store, symbols: list[str], rng: np.random.Generator) -> None:
    """Synthetic context for the market strategies, with realistic publication lags."""
    months = pd.date_range("2010-01-01", "2024-06-01", freq="MS")
    for ccy, lvl in (("USD", 1.5), ("EUR", 2.5), ("GBP", 3.0), ("JPY", 0.1), ("AUD", 3.5)):
        v = lvl + np.cumsum(rng.normal(0, 0.15, len(months)))
        store_series(st, f"RATE:{ccy}", _series(months, v, pd.Timedelta(days=30)))
    store_series(
        st,
        "DTB3",
        _series(months, 1.5 + np.cumsum(rng.normal(0, 0.1, len(months))), pd.Timedelta(days=1)),
    )
    weeks = pd.date_range("2010-01-05", "2024-06-25", freq="7D")  # Tuesdays
    h8 = pd.date_range("2018-01-01", "2024-06-30", freq="8h")
    for s in symbols:
        store_series(
            st,
            f"COT_COMM:{s}",
            _series(weeks, np.cumsum(rng.normal(0, 1, len(weeks))), pd.Timedelta(days=4)),
        )
        store_series(
            st,
            f"COT_NONCOMM:{s}",
            _series(weeks, rng.normal(0, 1, len(weeks)), pd.Timedelta(days=4)),
        )
        store_series(
            st, f"FUNDING:{s}", _series(h8, rng.normal(0.0001, 0.0002, len(h8)), pd.Timedelta(0))
        )
        store_series(
            st,
            f"OI:{s}",
            _series(h8, 1e6 * np.cumprod(1 + rng.normal(0.0005, 0.01, len(h8))), pd.Timedelta(0)),
        )
        q = pd.date_range("2012-01-25", "2024-06-01", freq="91D") + pd.Timedelta(hours=21)
        store_events(st, s, "earnings", [{"ts": t, "available_from": t} for t in q])
    # fmt: on


def store_bars(st: Store, sym: str, tf: str, cal: str, seed: int) -> None:
    a, b = SPAN[tf]
    raw = SyntheticAdapter(seed=seed, calendar_of=lambda _s: cal).fetch(sym, a, b, tf)
    bars, _ = normalize_bars(raw, symbol=sym, timeframe=tf, source="synthetic", calendar=cal,
                             fetched_at=LATE, finality=Finality())  # fmt: skip
    st.upsert_bars(bars)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    cfg = load_config(ROOT / "config" / "tradeos.yaml")
    cfg.data.primary, cfg.data.fallback = "synthetic", None
    inst = load_instruments(ROOT / "config" / "instruments.yaml")
    profiles = load_profiles(ROOT / "config" / "profiles.yaml")
    rng = np.random.default_rng(35)
    lines = [
        "| profile | symbol | bars | strategy | slice | trades | CAGR | Sharpe | max DD | buy&hold CAGR | note |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    with tempfile.TemporaryDirectory() as tmp, Store.open(Path(tmp)) as st:
        syms = sorted({p.watchlist[0] for p in profiles.values()})
        seed_context(st, syms, rng)
        for k, (pid, p) in enumerate(profiles.items()):
            sym = p.watchlist[0]
            cal = inst[sym].calendar if sym in inst else p.calendar
            store_bars(st, sym, p.timeframe, cal, 100 + k)
            for key in p.strategies:
                s = get_strategy(key)
                try:
                    runs = run_symbol(st, cfg, p, s, sym, instrument=inst.get(sym), persist=False)
                except (NoDataError, NotImplementedError, ValueError) as e:
                    lines.append(
                        f"| {pid} | {sym} | {p.timeframe} | {key} | - | - | - | - | - | - | not run: {e} |"
                    )
                    continue
                label = "oos" if "oos" in runs else "full"
                r = runs[label]
                m, bm = r.result.metrics, r.result.benchmark_metrics
                note = "; ".join(w for w in r.warnings if "short side" not in w)[:80]
                lines.append(
                    f"| {pid} | {sym} | {p.timeframe} | {key} | {label} | {r.result.n_trades} | "
                    f"{m.get('cagr', float('nan')):.3f} | {m.get('sharpe', float('nan')):.2f} | "
                    f"{m.get('max_drawdown', float('nan')):.3f} | {bm.get('cagr', float('nan')):.3f} | {note} |"
                )  # fmt: skip
                print(lines[-1], flush=True)
    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.write_text(
            "# Default profiles backtested on synthetic data (day 35)\n\n"
            "Synthetic random-walk bars and synthetic context series: the table shows that every "
            "profile runs end to end with its bar size, session and cost model. It says nothing "
            "about real markets. Long/flat only (the short side is Week 8).\n\n" + text,
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
