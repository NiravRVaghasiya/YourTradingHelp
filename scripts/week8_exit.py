"""Week 8 exit-criterion run on synthetic data (offline): writes docs/week8_exit_output.txt.

    python scripts/week8_exit.py [scratch-dir]

Copies config/ into a throw-away project, fetches synthetic bars for the swing_equity watchlist,
runs 12 strategy backtests on SPY, prints the leaderboard statistics, then
`tradeos portfolio backtest --profile swing_equity` and `tradeos regime compare`.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from typer.testing import CliRunner

ROOT = Path(__file__).resolve().parents[1]
KEYS = (
    "sma_cross@20_50,sma_cross@10_30,sma_cross@30_90,macd_cross@12_26_9,donchian@20,donchian@55,"
    "supertrend@10_3,rsi_extreme@14_30_70,bollinger_bounce@20_2,zscore_revert@20,roc@20,atr_breakout@14_2"
)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    from tradeos.backtest.leaderboard import compute_stat_checks
    from tradeos.cli import app
    from tradeos.core.config import load_config
    from tradeos.data.store import Store

    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    root = base / "w8exit"
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(ROOT / "config", root / "config")
    cfg = str(root / "config" / "tradeos.yaml")
    r = CliRunner()
    out: list[str] = []

    def run(args: list[str]) -> None:
        res = r.invoke(app, [*args, "--config", cfg])
        out.append("$ tradeos " + " ".join(args))
        out.append(res.output.rstrip())
        out.append(f"(exit {res.exit_code})\n")

    r.invoke(app, ["init", "--config", cfg])
    r.invoke(
        app, ["fetch", "--symbols", "SPY,AAPL,NVDA,MSFT", "--source", "synthetic", "--config", cfg]
    )
    r.invoke(
        app, ["backtest", "SPY", "--strategies", KEYS, "--profile", "swing_equity", "--config", cfg]
    )
    c = load_config(cfg)
    with Store.open(root / "data") as st:
        checks = compute_stat_checks(st, "swing_equity", "SPY", 252, c.backtest.stats)
    out.append(
        "Leaderboard statistics, SPY, swing_equity (synthetic random walk, 12 configurations)"
    )
    out.append(
        f"{'strategy':24}{'CI low':>8}{'CI high':>8}{'DSR':>7}{'PBO':>7}{'trials':>7}  badge"
    )
    for v in sorted(checks.values(), key=lambda x: x["strategy_key"]):
        out.append(
            f"{v['strategy_key']:24}{v['ci_low']:8.2f}{v['ci_high']:8.2f}{v['dsr']:7.2f}"
            f"{v['pbo']:7.2f}{v['n_trials']:7d}  {v['badge']}"
        )
    robust = sum(v["badge"] == "robust" for v in checks.values())
    out.append(f"robust: {robust} of {len(checks)}\n")
    run(["portfolio", "backtest", "--profile", "swing_equity"])
    run(["regime", "compare", "--profile", "swing_equity"])
    run(["pairs", "screen", "--profile", "swing_equity"])
    text = "\n".join(out) + "\n"
    (ROOT / "docs" / "week8_exit_output.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
