"""Backtest Auditor checks, computed in code (spec 6.8.4). The LLM only phrases the result.

| Check | Low trust if |
| Out-of-sample trade count | fewer than 30 trades |
| Multiple testing | Sharpe below the best-of-N random line (the leaderboard formula, spec 6.5) |
| Cost fragility | Sharpe at double costs <= 0 (not computed for retraining strategies) |
| Recency | the last 12 months' Sharpe is below 0 while the full period is above 0.5 |
| Regime dependence | over 80% of the profit comes from a single regime |
| Deflated Sharpe | below 0.95 (spec 6.5 `stats.py`, deflated by the trial count) |
| PBO | above 0.5 (validation slice; `not computed` with fewer than 10 configurations) |
| Parameter stability | a neighbouring grid cell has a Sharpe below 50% of the chosen cell's (needs a stored grid) |

No stored out-of-sample run for a voter means "insufficient evidence": low trust.
`judge_checks` is the pure rule set (also used by the Auditor eval with seeded numbers);
`audit_voters` gathers the numbers from the stored runs and calls it.
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any

import numpy as np
import pandas as pd

from yourtradinghelp.backtest.costs import get_cost_model
from yourtradinghelp.backtest.engine import run_backtest
from yourtradinghelp.backtest.runner import params_from_config
from yourtradinghelp.core.config import Config
from yourtradinghelp.data.indicator_context import build_context
from yourtradinghelp.data.store import Store
from yourtradinghelp.ensemble.regime import detect_regime
from yourtradinghelp.profiles.model import Profile
from yourtradinghelp.scan import latest_signal_frame
from yourtradinghelp.strategies.registry import get_strategy

log = logging.getLogger(__name__)
MIN_TRADES, COST_MULT, RECENT_MONTHS, REGIME_LIMIT_PCT = 30, 2, 12, 80
DSR_MIN, PBO_MAX, NEIGHBOUR_SHARE = 0.95, 0.5, 0.5


def _oos_rows(store: Store, profile_id: str, symbol: str) -> pd.DataFrame:
    return store.query_df(
        """SELECT run_id, strategy_key, "start", "end", metrics, n_trades FROM backtest_runs
           WHERE profile_id=? AND symbol=? AND slice='oos' ORDER BY created_at DESC""",
        [profile_id, symbol],
    ).drop_duplicates("strategy_key")


def multiple_testing_line(rows: pd.DataFrame) -> tuple[float | None, int]:
    n = len(rows)
    if n < 2:
        return None, n
    ses = [
        1.0
        / math.sqrt(max((pd.Timestamp(r["end"]) - pd.Timestamp(r["start"])).days / 365.25, 1e-9))
        for _, r in rows.iterrows()
    ]
    return float(math.sqrt(2 * math.log(n)) * np.mean(ses)), n


def _sharpe(r: np.ndarray) -> float:
    r = r[np.isfinite(r)]
    return (
        float("nan") if len(r) < 20 or r.std() == 0 else float(r.mean() / r.std() * math.sqrt(252))
    )


def _stat_checks(store: Store, cfg: Config, profile: Profile, symbol: str) -> dict[str, Any]:
    from types import SimpleNamespace

    from yourtradinghelp.backtest.leaderboard import compute_stat_checks
    from yourtradinghelp.profiles.model import for_instrument

    row = store.query_one("SELECT asset_class FROM instruments WHERE symbol=?", [symbol])
    inst = SimpleNamespace(asset_class=row[0]) if row and row[0] else None
    ppy = for_instrument(profile, inst).periods_per_year
    try:
        return compute_stat_checks(
            store, profile.id, symbol, ppy, cfg.backtest.stats, persist=False
        )
    except Exception as e:  # the audit must not break a brief
        log.warning("statistics not computed for %s: %s", symbol, e)
        return {}


def neighbour_ratio(store: Store, key: str) -> float | None:
    """Lowest neighbour Sharpe / chosen Sharpe in the latest stored grid of `key` (None: no grid
    or a chosen Sharpe at or below 0, where the ratio means nothing)."""
    df = store.query_df(
        "SELECT sharpe_matrix, chosen_params FROM robustness_runs WHERE strategy_key=?", [key]
    )
    if df.empty:
        return None
    m = df.iloc[-1]
    sh = np.array(
        [[np.nan if v is None else v for v in row] for row in json.loads(m["sharpe_matrix"])],
        dtype=float,
    )
    i, j = json.loads(m["chosen_params"])["cell"]
    base = sh[i, j]
    if not np.isfinite(base) or base <= 0:
        return None
    nb = [
        sh[a, b]
        for a in range(max(i - 1, 0), min(i + 2, sh.shape[0]))
        for b in range(max(j - 1, 0), min(j + 2, sh.shape[1]))
        if (a, b) != (i, j) and np.isfinite(sh[a, b])
    ]
    return round(float(min(nb) / base), 2) if nb else None


def judge_checks(
    *,
    oos_trades: int | None,
    oos_sharpe: float | None,
    line: float | None,
    trials: int,
    sharpe_2x: float | None,
    recent: float | None,
    full: float | None,
    regime_share: float | None,
    dsr: float | None = None,
    pbo: float | None = None,
    neighbour_ratio: float | None = None,
) -> tuple[dict[str, str], list[str], str]:
    """(checks, reasons, code_trust). A check with no input is `not computed`."""
    checks: dict[str, str] = {}
    reasons: list[str] = []
    if oos_trades is None or oos_sharpe is None:
        return {}, ["no out-of-sample backtest on record: insufficient evidence"], "low"
    low = False
    checks["trade_count"] = "fail" if oos_trades < MIN_TRADES else "pass"
    if oos_trades < MIN_TRADES:
        low = True
        reasons.append(f"only {oos_trades} out-of-sample trades, minimum {MIN_TRADES}")
    if line is None:
        checks["multiple_testing"] = "not computed"
    elif oos_sharpe < line:
        checks["multiple_testing"], low = "fail", True
        reasons.append(
            f"Sharpe {oos_sharpe:.2f} is below the multiple-testing line {line:.2f} for {trials} trials"
        )
    else:
        checks["multiple_testing"] = "pass"
    if sharpe_2x is None:
        checks["cost_fragility"] = "not computed"
    elif sharpe_2x <= 0:
        checks["cost_fragility"], low = "fail", True
        reasons.append(f"Sharpe at double costs is {sharpe_2x:.2f}, not above 0")
    else:
        checks["cost_fragility"] = "pass"
    if recent is None or full is None or not (np.isfinite(recent) and np.isfinite(full)):
        checks["recency"] = "not computed"
    elif recent < 0 and full > 0.5:
        checks["recency"], low = "fail", True
        reasons.append(
            f"the last {RECENT_MONTHS} months Sharpe is {recent:.2f} while the full period is {full:.2f}"
        )
    else:
        checks["recency"] = "pass"
    if regime_share is None:
        checks["regime_dependence"] = "not computed"
    elif regime_share > REGIME_LIMIT_PCT:
        checks["regime_dependence"], low = "fail", True
        reasons.append(
            f"{regime_share:.0f}% of the profit comes from one regime, limit {REGIME_LIMIT_PCT}%"
        )
    else:
        checks["regime_dependence"] = "pass"
    if dsr is None:
        checks["deflated_sharpe"] = "not computed"
    elif dsr < DSR_MIN:
        checks["deflated_sharpe"], low = "fail", True
        reasons.append(f"Deflated Sharpe {dsr:.2f} is below {DSR_MIN:.2f} for {trials} trials")
    else:
        checks["deflated_sharpe"] = "pass"
    if pbo is None:
        checks["pbo"] = "not computed"
    elif pbo > PBO_MAX:
        checks["pbo"], low = "fail", True
        reasons.append(f"probability of backtest overfitting {pbo:.2f} is above {PBO_MAX:.2f}")
    else:
        checks["pbo"] = "pass"
    if neighbour_ratio is None:
        checks["parameter_stability"] = "not computed"
    elif neighbour_ratio < NEIGHBOUR_SHARE:
        checks["parameter_stability"], low = "fail", True
        reasons.append(
            f"a neighbouring parameter set reaches {neighbour_ratio:.2f} of the chosen Sharpe, below {NEIGHBOUR_SHARE:.2f}"
        )
    else:
        checks["parameter_stability"] = "pass"
    if low:
        return checks, reasons, "low"
    passed = sum(v == "pass" for v in checks.values())
    return checks, reasons, "high" if passed >= 4 else "medium"


def audit_voters(
    store: Store, cfg: Config, profile: Profile, symbol: str, voters: list[str], bars: pd.DataFrame
) -> dict[str, Any]:
    rows = _oos_rows(store, profile.id, symbol)
    line, trials = multiple_testing_line(rows)
    stats = _stat_checks(store, cfg, profile, symbol)
    by_key = {r["strategy_key"]: r for _, r in rows.iterrows()}
    regime: pd.Series | None = None
    per: list[dict[str, Any]] = []
    board: list[dict[str, Any]] = []
    for key in voters:
        p: dict[str, Any] = {
            "strategy_key": key, "oos_trades": None, "oos_sharpe": None, "sharpe_2x_cost": None,
            "recent_sharpe": None, "full_sharpe": None, "regime_top_share_pct": None,
            "dsr": None, "pbo": None, "neighbour_ratio": neighbour_ratio(store, key),
        }  # fmt: skip
        r = by_key.get(key)
        if r is not None:
            m = json.loads(r["metrics"])
            p["oos_trades"], p["oos_sharpe"] = (
                int(r["n_trades"]),
                round(float(m.get("sharpe", float("nan"))), 2),
            )
            st = stats.get(str(r["run_id"]), {})
            p["dsr"] = None if st.get("dsr") is None else round(float(st["dsr"]), 2)
            p["pbo"] = None if st.get("pbo") is None else round(float(st["pbo"]), 2)
            board.append(
                {"strategy_key": key, "oos_sharpe": p["oos_sharpe"], "oos_trades": p["oos_trades"]}
            )
            strat = get_strategy(key)
            if not strat.is_trainable():  # retraining strategies are not rerun at double costs here
                try:
                    sig = latest_signal_frame(
                        strat, bars, build_context(store, cfg, profile, symbol, bars)
                    )
                    costs = get_cost_model(
                        profile.cost_model,
                        cfg.costs.model_copy(update={"fee_bps": cfg.costs.fee_bps * COST_MULT, "slippage_bps": cfg.costs.slippage_bps * COST_MULT}),
                    )  # fmt: skip
                    start = int(bars.index.searchsorted(pd.Timestamp(r["start"], tz="UTC")))
                    if start >= len(bars) - 30:  # the stored run starts after the bars visible now
                        raise ValueError("OOS window not inside the visible bars")
                    out = run_backtest(
                        bars,
                        sig,
                        costs,
                        params_from_config(cfg, profile, strat),
                        symbol=symbol,
                        strategy_key=key,
                        start=max(start, 1),
                    )
                    p["sharpe_2x_cost"] = round(float(out.metrics.get("sharpe", float("nan"))), 2)
                except Exception as e:  # the audit must not break a brief
                    log.warning("cost check not computed for %s: %s", key, e)
            eq = store.query_df(
                "SELECT ts, equity FROM equity_curves WHERE run_id=? ORDER BY ts", [r["run_id"]]
            )
            if len(eq) > 300:
                ret = eq["equity"].pct_change().to_numpy()
                p["full_sharpe"], p["recent_sharpe"] = (
                    round(_sharpe(ret), 2),
                    round(_sharpe(ret[-252:]), 2),
                )
            tr = store.query_df(
                "SELECT entry_ts, pnl FROM backtest_trades WHERE run_id=? AND pnl IS NOT NULL",
                [r["run_id"]],
            )
            if len(tr) >= 5 and tr["pnl"].clip(lower=0).sum() > 0:
                if regime is None:
                    regime = detect_regime(bars)
                reg = regime.reindex(
                    pd.DatetimeIndex(pd.to_datetime(tr["entry_ts"], utc=True)), method="ffill"
                )
                gains = tr.assign(reg=reg.to_numpy()).query("pnl > 0").groupby("reg")["pnl"].sum()
                p["regime_top_share_pct"] = (
                    round(100.0 * float(gains.max() / gains.sum()), 0) if len(gains) else 0.0
                )
        checks, reasons, trust = judge_checks(
            oos_trades=p["oos_trades"], oos_sharpe=p["oos_sharpe"], line=line, trials=trials, sharpe_2x=p["sharpe_2x_cost"],
            recent=p["recent_sharpe"], full=p["full_sharpe"], regime_share=p["regime_top_share_pct"],
            dsr=p["dsr"], pbo=p["pbo"], neighbour_ratio=p["neighbour_ratio"],
        )  # fmt: skip
        p["checks"], p["reasons"], p["code_trust"] = checks, reasons, trust
        per.append(p)
    return {
        "per_strategy": per, "multiple_testing_line": None if line is None else round(line, 2), "trials": trials,
        "min_trades": MIN_TRADES, "cost_multiplier": COST_MULT, "recency_months": RECENT_MONTHS,
        "regime_share_limit_pct": REGIME_LIMIT_PCT, "dsr_min": DSR_MIN, "pbo_max": PBO_MAX,
        "neighbour_share_min": NEIGHBOUR_SHARE,
        "leaderboard": board,
    }  # fmt: skip
