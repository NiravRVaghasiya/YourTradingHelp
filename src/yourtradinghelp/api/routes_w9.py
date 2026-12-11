"""Week 9 routes (spec 8.2): portfolio plan, portfolio backtest, robustness, regime compare, pair
series and the paper-trading module.

Results of the portfolio backtest and of `regime/compare` are returned as JSON in the finished
job's `result_ref` (no table stores them; deviation 148). Robustness runs are read from
`robustness_runs`. Paper routes build the broker lazily: with `paper.enabled: false`, or with
`alpaca_paper` and no keys, no broker is built and nothing touches the network.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, cast

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from yourtradinghelp.api.jobs import JobContext
from yourtradinghelp.api.models import JobRef
from yourtradinghelp.core.ids import canonical_json
from yourtradinghelp.paper import tracking
from yourtradinghelp.paper.engine import PaperEngine
from yourtradinghelp.paper.factory import kill_without_database, make_broker
from yourtradinghelp.paper.state import write_kill_flag
from yourtradinghelp.paper.types import PaperError, PaperGuardError
from yourtradinghelp.portfolio.plan import build_plan, load_plan

log = logging.getLogger(__name__)
MAX_POINTS = 700


class ProfileBody(BaseModel):
    profile: str | None = None


class RobustnessBody(BaseModel):
    symbol: str
    strategy_key: str
    grid: str = Field(description="fast=10:40:5,slow=30:120:10")
    profile: str | None = None


class KillBody(BaseModel):
    reason: str | None = None


class ResetBody(BaseModel):
    by: str | None = None


def _clean(v: Any) -> Any:
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_clean(x) for x in v]
    return v


def _cd(v: Any) -> dict[str, Any]:
    out: dict[str, Any] = _clean(v)
    return out


def _thin(df: pd.DataFrame, n: int = MAX_POINTS) -> pd.DataFrame:
    return df if len(df) <= n else df.iloc[np.linspace(0, len(df) - 1, n).astype(int)]


def paper_engine(eng: Any, *, create: bool = True) -> PaperEngine | None:
    """The engine's paper engine; rebuilt (session stopped) when the config object changed."""
    pe = getattr(eng, "_paper", None)
    if pe is not None and pe.cfg is eng.cfg:
        return cast(PaperEngine, pe)
    if not create:
        return None
    broker = make_broker(
        eng.cfg, eng.profiles, eng.instruments, eng.store.data_dir, eng.store,
        env=eng.env, transport=getattr(eng, "paper_transport", None),
    )  # fmt: skip
    if broker is None:
        return None

    def notify(text: str) -> None:
        for ch in eng.dispatcher.channels:
            try:
                ch.send(text)
            except Exception as e:  # noqa: BLE001 - an alert channel must not break trading
                log.warning("paper alert not sent: %s", type(e).__name__)

    pe = PaperEngine(
        eng.store, eng.cfg, eng.profiles, broker, eng.store.data_dir, notify=notify,
        emit=eng.bus.publish,
    )  # fmt: skip
    eng._paper = pe
    return pe


def after_scheduled_scan(eng: Any, profile_id: str, scan_id: str) -> None:
    """Called by the scheduler after a scan: orders only when the session is running."""
    pe = paper_engine(eng, create=False)
    if pe is not None and pe.running:
        try:
            pe.after_scan(profile_id, scan_id)
            pe.sync()
        except PaperError as e:
            log.warning("paper step failed: %s", e)


def register(app: FastAPI, p: str, auth: Callable[..., Any]) -> None:
    E = Depends(auth)

    def prof(eng: Any, pid: str | None) -> Any:
        return eng.profile(pid)

    # ---- portfolio plan, portfolio backtest --------------------------------------------------
    @app.get(f"{p}/portfolio/plan", tags=["portfolio"])
    def portfolio_plan(profile: str | None = None, eng: Any = E) -> dict[str, Any]:
        pr = prof(eng, profile)
        plan = load_plan(eng.store, pr.id)
        if plan is None:
            r = eng.store.query_one(
                "SELECT scan_id FROM scans WHERE profile_id=? AND status='done' "
                "ORDER BY bar_close_ts DESC LIMIT 1",
                [pr.id],
            )
            plan = build_plan(eng.store, eng.cfg, pr, str(r[0])) if r else None
        if plan is None:
            raise HTTPException(404, f"no portfolio plan for {pr.id}; run a scan first")
        out = plan.as_json()
        out["caps"] = {
            "max_gross": eng.cfg.portfolio.max_gross, "max_net": eng.cfg.portfolio.max_net,
            "max_position_pct": eng.cfg.risk.max_position_pct,
            "max_cluster_weight": eng.cfg.portfolio.model_dump().get("max_cluster_weight", 0.40),
        }  # fmt: skip
        return _cd(out)

    @app.post(f"{p}/backtest/portfolio", status_code=202, response_model=JobRef, tags=["jobs"])
    def post_portfolio_bt(body: ProfileBody, eng: Any = E) -> JobRef:
        from yourtradinghelp.portfolio.portfolio_bt import portfolio_backtest

        pr = prof(eng, body.profile)

        def job(ctx: JobContext) -> str:
            ctx.progress(0.05, "portfolio backtest")
            res = portfolio_backtest(eng.store, eng.cfg, pr, eng.instruments)
            ctx.progress(0.95, "done")
            eq = _thin(res.equity.assign(ts=res.equity["ts"].astype(str)))
            doc = {
                "profile": pr.id, "symbols": res.symbols, "slices": res.slices,
                "violations": res.violations, "checks": res.checks, "split_date": str(res.split_date),
                "equity": eq.to_dict(orient="records"),
            }  # fmt: skip
            return canonical_json(_clean(doc))

        return JobRef(job_id=eng.runner.submit("backtest", {"portfolio": pr.id}, job))

    def _job_json(eng: Any, job_id: str) -> dict[str, Any]:
        j = eng.runner.get(job_id)
        if j is None:
            raise HTTPException(404, "unknown job")
        if j["status"] != "done":
            return {"job_id": job_id, "status": j["status"], "error": j["error"], "result": None}
        return {
            "job_id": job_id,
            "status": "done",
            "error": None,
            "result": json.loads(j["result_ref"]),
        }

    @app.get(f"{p}/backtest/portfolio/{{run_id}}", tags=["jobs"])
    def get_portfolio_bt(run_id: str, eng: Any = E) -> dict[str, Any]:
        return _job_json(eng, run_id)

    # ---- robustness -----------------------------------------------------------------------------
    @app.post(f"{p}/backtest/robustness", status_code=202, response_model=JobRef, tags=["jobs"])
    def post_robustness(body: RobustnessBody, eng: Any = E) -> JobRef:
        from yourtradinghelp.backtest.robustness import grid_backtest, parse_grid

        pr = prof(eng, body.profile)
        try:
            grid = parse_grid(body.grid)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

        def job(ctx: JobContext) -> str:
            ctx.progress(0.05, "robustness grid")
            grid_backtest(
                eng.store, eng.cfg, pr, body.strategy_key, body.symbol, grid,
                instrument=eng.instruments.get(body.symbol),
            )  # fmt: skip
            from yourtradinghelp.core.ids import stable_hash

            return stable_hash("grid", pr.id, body.symbol, body.strategy_key, canonical_json(grid))

        return JobRef(job_id=eng.runner.submit("robustness", body.model_dump(), job))

    def _robust_row(r: pd.Series) -> dict[str, Any]:
        grid = json.loads(r["grid"])
        chosen = json.loads(r["chosen_params"])
        return {
            "run_id": r["run_id"], "strategy_key": r["strategy_key"], "symbol": grid.get("symbol"),
            "profile": grid.get("profile"), "names": grid.get("names"), "axes": grid.get("axes"),
            "sharpe": json.loads(r["sharpe_matrix"]), "smoothness": float(r["smoothness"]),
            "spike": bool(float(r["smoothness"]) < 0.5), "chosen": chosen.get("cell"),
            "chosen_params": chosen.get("params"),
        }  # fmt: skip

    @app.get(f"{p}/backtest/robustness", tags=["jobs"])
    def list_robustness(symbol: str | None = None, eng: Any = E) -> dict[str, Any]:
        df = eng.store.query_df("SELECT * FROM robustness_runs ORDER BY run_id")
        rows = [_robust_row(r) for _, r in df.iterrows()]
        if symbol:
            rows = [r for r in rows if r["symbol"] == symbol]
        return {"runs": _clean(rows)}

    @app.get(f"{p}/backtest/robustness/{{run_id}}", tags=["jobs"])
    def get_robustness(run_id: str, eng: Any = E) -> dict[str, Any]:
        df = eng.store.query_df("SELECT * FROM robustness_runs WHERE run_id=?", [run_id])
        if df.empty:
            raise HTTPException(404, "unknown robustness run")
        return _cd(_robust_row(df.iloc[0]))

    # ---- regime compare ---------------------------------------------------------------------------
    @app.post(f"{p}/regime/compare", status_code=202, response_model=JobRef, tags=["jobs"])
    def post_regime_compare(body: ProfileBody, eng: Any = E) -> JobRef:
        from yourtradinghelp.ensemble.compare import regime_compare

        pr = prof(eng, body.profile)

        def job(ctx: JobContext) -> str:
            ctx.progress(0.05, "regime compare")
            res = regime_compare(eng.store, eng.cfg, pr)
            return canonical_json(
                _clean(
                    {"profile": pr.id, "rows": res.rows, "winner": res.winner, "reason": res.reason}
                )
            )

        return JobRef(job_id=eng.runner.submit("backtest", {"regime_compare": pr.id}, job))

    @app.get(f"{p}/regime/compare/{{job_id}}", tags=["jobs"])
    def get_regime_compare(job_id: str, eng: Any = E) -> dict[str, Any]:
        return _job_json(eng, job_id)

    # ---- indicator scorecard (6.2.5) ----------------------------------------------------------------
    @app.get(f"{p}/indicators/scorecard", tags=["data"])
    def scorecard(
        symbol: str, profile: str | None = None, horizon: int | None = None, limit: int = 200, eng: Any = E
    ) -> dict[str, Any]:  # fmt: skip
        pr = prof(eng, profile)
        sql = "SELECT * FROM indicator_scorecard WHERE symbol=? AND profile_id=?"
        args: list[Any] = [symbol, pr.id]
        if horizon:
            sql += " AND horizon=?"
            args.append(horizon)
        df = eng.store.query_df(sql, args)
        n = int(df["n_trials"].iloc[0]) if len(df) else 0
        df = df.reindex(df["ic"].abs().sort_values(ascending=False).index).head(limit)
        import math

        r0 = eng.store.query_one(
            "SELECT count(*) FROM bars WHERE symbol=? AND timeframe=? AND is_final",
            [symbol, pr.timeframe],
        )
        t = max(int((r0[0] if r0 else 0) * eng.cfg.backtest.validation_fraction), 2)
        return _cd({
            "symbol": symbol, "profile": pr.id, "slice": "validation", "n_trials": n,
            "expected_best_ic": math.sqrt(2 * math.log(max(n, 2)) / t) if n else None,
            "rows": [
                {"output": r.indicator_id, "horizon": int(r.horizon), "ic": r.ic, "hit_rate": r.hit_rate,
                 "stability": r.stability, "uniqueness": r.uniqueness}
                for r in df.itertuples()
            ],
        })  # fmt: skip

    @app.post(f"{p}/indicators/scorecard", status_code=202, response_model=JobRef, tags=["jobs"])
    def post_scorecard(symbol: str, profile: str | None = None, eng: Any = E) -> JobRef:
        from yourtradinghelp.features.scorecard import compute_scorecard

        pr = prof(eng, profile)

        def job(ctx: JobContext) -> str:
            ctx.progress(0.05, "indicator scorecard")
            res = compute_scorecard(eng.store, eng.cfg, pr, symbol)
            return str(res["n_trials"])

        return JobRef(
            job_id=eng.runner.submit("scorecard", {"symbol": symbol, "profile": pr.id}, job)
        )

    # ---- pair series -------------------------------------------------------------------------------
    @app.get(f"{p}/pairs/{{pair_id}}/series", tags=["signals"])
    def pair_series(pair_id: str, limit: int = 300, eng: Any = E) -> dict[str, Any]:
        from yourtradinghelp.strategies.statarb.pairs_coint import pair_signals

        df = eng.store.query_df("SELECT * FROM pairs WHERE pair_id=?", [pair_id])
        if df.empty:
            raise HTTPException(404, "unknown pair; run the screen first")
        r = df.iloc[0]
        pr = prof(eng, str(r["profile_id"]))
        ba = eng.store.read_bars(str(r["symbol_a"]), pr.timeframe, final_only=True)
        bb = eng.store.read_bars(str(r["symbol_b"]), pr.timeframe, final_only=True)
        idx = ba.index.intersection(bb.index)
        if len(idx) < 300:
            raise HTTPException(404, "not enough common bars for this pair")
        ca, cb = ba.loc[idx, "close"], bb.loc[idx, "close"]
        pc = eng.cfg.pairs or {}
        state, z, beta, _ = pair_signals(
            ca, cb, lookback=int(pc.get("lookback", 60)), hedge=str(pc.get("hedge", "ols"))
        )  # fmt: skip
        la, lb = np.log(ca.to_numpy(float)), np.log(cb.to_numpy(float))
        spread = la - beta * lb
        n = min(limit, len(idx))
        rows = [
            {"ts": idx[i].strftime("%Y-%m-%dT%H:%M:%SZ"), "spread": spread[i], "z": z[i], "beta": beta[i],
             "state": int(state[i]), "close_a": float(ca.iloc[i]), "close_b": float(cb.iloc[i])}
            for i in range(len(idx) - n, len(idx))
        ]  # fmt: skip
        s = int(state[-1])
        legs = (
            []
            if s == 0
            else [
                {"symbol": str(r["symbol_a"]), "side": "BUY" if s > 0 else "SELL", "weight": 1.0},
                {"symbol": str(r["symbol_b"]), "side": "SELL" if s > 0 else "BUY", "weight": float(beta[-1])},
            ]
        )  # fmt: skip
        return _cd({
            "pair_id": pair_id, "a": r["symbol_a"], "b": r["symbol_b"], "status": r["status"],
            "coint_p": float(r["coint_p"]), "half_life": float(r["half_life"]), "series": rows, "legs": legs,
        })  # fmt: skip

    # ---- paper trading --------------------------------------------------------------------------------
    def need(eng: Any) -> PaperEngine:
        if not eng.cfg.paper.enabled:
            raise HTTPException(409, "paper trading is off (paper.enabled: false)")
        pe = paper_engine(eng)
        if pe is None:
            raise HTTPException(
                409, "no Alpaca paper keys: set ALPACA_KEY_ID and ALPACA_SECRET (paper keys)"
            )
        return pe

    @app.get(f"{p}/paper/status", tags=["paper"])
    def paper_status(eng: Any = E) -> dict[str, Any]:
        if not eng.cfg.paper.enabled:
            return {
                "enabled": False,
                "broker": eng.cfg.paper.broker,
                "running": False,
                "tripped": False,
            }
        pe = paper_engine(eng)
        if pe is None:
            return {"enabled": True, "broker": eng.cfg.paper.broker, "running": False, "tripped": False,
                    "error": "no Alpaca paper keys set"}  # fmt: skip
        return _cd(pe.status())

    @app.get(f"{p}/paper/orders", tags=["paper"])
    def paper_orders(eng: Any = E) -> dict[str, Any]:
        pe = need(eng)
        if pe.running:
            pe.sync(datetime.now(UTC))
        return {"orders": _clean(pe.orders())}

    @app.get(f"{p}/paper/positions", tags=["paper"])
    def paper_positions(eng: Any = E) -> dict[str, Any]:
        return {"positions": _clean(need(eng).positions())}

    @app.get(f"{p}/paper/events", tags=["paper"])
    def paper_events(eng: Any = E) -> dict[str, Any]:
        return {"events": need(eng).state.events(100)}

    @app.get(f"{p}/paper/tracking", tags=["paper"])
    def paper_tracking(profile: str | None = None, eng: Any = E) -> dict[str, Any]:
        pe = need(eng)
        pid = profile or (
            pe.paper_profiles[0].id if pe.paper_profiles else eng.cfg.profiles.active[0]
        )
        return _cd(
            tracking.report(eng.store, eng.cfg, eng.profile(pid), eng.instruments, pe.broker.name)
        )

    @app.post(f"{p}/paper/start", tags=["paper"])
    def paper_start(eng: Any = E) -> dict[str, Any]:
        pe = need(eng)
        try:
            pe.start()
        except PaperGuardError as e:
            raise HTTPException(409, str(e)) from e
        return _cd(pe.status())

    @app.post(f"{p}/paper/stop", tags=["paper"])
    def paper_stop(eng: Any = E) -> dict[str, Any]:
        pe = need(eng)
        pe.stop()
        return _cd(pe.status())

    @app.post(f"{p}/paper/kill", tags=["paper"])
    def paper_kill(body: KillBody | None = None, eng: Any = E) -> dict[str, Any]:
        reason = (body.reason if body and body.reason else None) or "manual kill (app)"
        write_kill_flag(eng.store.data_dir, reason, eng.cfg.paper.broker)  # first, always
        pe = paper_engine(eng)
        if pe is None:  # no broker could be built (no keys): the flag is the kill
            res = kill_without_database(
                eng.cfg, eng.profiles, eng.instruments, eng.store.data_dir, reason, env=eng.env
            )
            return {
                "tripped": True,
                "reason": reason,
                "flattened": bool(res.get("flattened")),
                "note": res.get("note"),
            }
        return pe.kill(reason, manual=True)

    @app.post(f"{p}/paper/reset", tags=["paper"])
    def paper_reset(body: ResetBody | None = None, eng: Any = E) -> dict[str, Any]:
        pe = need(eng)
        try:
            pe.reset((body.by if body and body.by else None) or "app")
        except PaperGuardError as e:
            raise HTTPException(409, str(e)) from e
        return _cd(pe.status())

    @app.post(f"{p}/paper/sync", tags=["paper"])
    def paper_sync(eng: Any = E) -> dict[str, Any]:
        pe = need(eng)
        mism = pe.sync(datetime.now(UTC))
        return {"mismatches": [m.__dict__ for m in mism], "status": _clean(pe.status())}
