"""Week 9 exit-criterion run: a simulated paper week on synthetic demo data (local broker).

python scripts/week9_paper_week.py > docs/week9_paper_session_output.txt
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from tests.paper_helpers import PID, make_engine, make_world  # noqa: E402

from tradeos.paper import tracking  # noqa: E402
from tradeos.paper.simulate import simulate_week  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
with tempfile.TemporaryDirectory() as d:
    st, cfg, profiles, inst, data_dir = make_world(Path(d))
    eng = make_engine(st, cfg, profiles, inst, data_dir)
    print("paper week on synthetic demo data, local broker, profile", PID)
    rows = simulate_week(st, cfg, profiles[PID], eng, days=5)
    print(
        f"{'day':4}{'scan close':12}{'orders':>7}{'sent':>6}{'mismatch':>9}{'positions':>10}{'equity':>12}  note"
    )
    for r in rows:
        print(
            f"{r['day']:<4}{r['scan_close']:12}{r['orders']:>7}{r['sent']:>6}{r['mismatches']:>9}"
            f"{r['positions']:>10}{(r['equity'] or 0):>12.2f}  {r['skipped'] or ''}"
        )
    print("total reconciliation mismatches:", sum(r["mismatches"] for r in rows))
    print("fills:", st.query_one("SELECT count(*) FROM paper_orders WHERE status='filled'")[0])
    rep = tracking.report(st, cfg, profiles[PID], inst, "local")
    print(
        "tracking error vs shadow backtest:", rep["tracking_error"], " final gap:", rep["final_gap"]
    )
    res = eng.kill("exit-criterion kill", manual=True)
    print(
        "kill:",
        res,
        "| broker positions after:",
        eng.broker.positions(),
        "| tripped:",
        eng.state.is_tripped(),
    )
    st.close()
