"""FastAPI engine (spec 8.2): REST under /api/v1, `/health` and `/ws` unprefixed.

The engine opens the DuckDB store once (holding the engine lock for its lifetime), runs jobs on
a worker pool and is the only writer. Week 2 serves the routes whose layers exist; the rest of
section 8.2 (briefs, agents, LLM, paper, pairs, portfolio, news, XTB import, settings PUT,
secrets PUT, auth) lands with its layer.

Security (spec section 10): bound to loopback by the caller, per-run bearer token on every
route except /health, Host header allow-list, WebSocket Origin allow-list, no secret values in
any response.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import secrets
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import (
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from yourtradinghelp import __version__
from yourtradinghelp.agents.factory import make_router
from yourtradinghelp.agents.llm.routing import LLMRouter
from yourtradinghelp.agents.llm.types import Transport, UrllibTransport
from yourtradinghelp.alerts.dispatcher import Dispatcher, build_channels
from yourtradinghelp.api.auth import (
    COOKIE,
    AuthState,
    csrf_ok,
    load_auth,
    register_auth_routes,
)
from yourtradinghelp.api.bus import EventBus
from yourtradinghelp.api.config_io import SECRET_NAMES, load_dotenv, make_private
from yourtradinghelp.api.jobs import JobContext, JobRunner
from yourtradinghelp.api.models import JobRef
from yourtradinghelp.api.routes_agents import register as register_agent_routes
from yourtradinghelp.api.routes_settings import register as register_settings_routes
from yourtradinghelp.api.routes_w5 import register as register_w5_routes
from yourtradinghelp.api.routes_w9 import after_scheduled_scan
from yourtradinghelp.api.routes_w9 import register as register_w9_routes
from yourtradinghelp.backtest.runner import NoDataError, run_symbol, stored_run
from yourtradinghelp.core.config import (
    Config,
    ConfigError,
    DataSource,
    load_config,
    load_instruments,
)
from yourtradinghelp.data.indicator_context import build_context as build_indicator_context
from yourtradinghelp.data.lock import EngineBusy
from yourtradinghelp.data.store import Store
from yourtradinghelp.ensemble.combiner import counted
from yourtradinghelp.ensemble.regime import detect_regime
from yourtradinghelp.features.base import IndicatorContext, IndicatorError
from yourtradinghelp.features.redundancy import indicator_matrix, redundancy_report
from yourtradinghelp.features.registry import get_indicator, list_indicators
from yourtradinghelp.paper.state import read_kill_flag
from yourtradinghelp.pipeline import run_pipeline
from yourtradinghelp.profiles.loader import load_profiles
from yourtradinghelp.profiles.model import for_instrument
from yourtradinghelp.scan import planned_scan_id
from yourtradinghelp.scheduler import Scheduler
from yourtradinghelp.strategies.base import StrategyError
from yourtradinghelp.strategies.registry import get_strategy, list_strategies

log = logging.getLogger(__name__)
BARS_PAGE_MAX = 20000


# Tauri 2 serves the app from its own scheme. Expected values, NOT yet verified on a real build
# (spec 8.4 says the day-22 smoke test must confirm them before they become defaults).
DESKTOP_ORIGINS = ["tauri://localhost", "http://tauri.localhost", "https://tauri.localhost"]


class HostedStartError(RuntimeError):
    """Hosted mode refused to start (no password, or no HTTPS address)."""


class ScanRequest(BaseModel):
    symbols: list[str] | None = None
    profile: str | None = None
    explain: bool = False  # write a brief per signal (agents) and send alerts


class BacktestRequest(BaseModel):
    symbol: str
    strategy_keys: list[str] = Field(min_length=1)
    profile: str | None = None
    start: date | None = None
    end: date | None = None


class FetchRequest(BaseModel):
    symbols: list[str] | None = None  # default: the watchlist
    source: DataSource | None = None  # default: data.primary, then data.fallback
    timeframe: str = "1d"
    drop_invalid: bool = False


class Health(BaseModel):
    status: str
    version: str


class Engine:
    """Everything a request needs, built at startup."""

    def __init__(self, store: Store, cfg: Config, config_dir: Path, token: str) -> None:
        self.store, self.cfg, self.config_dir, self.token = store, cfg, config_dir, token
        self.instruments = load_instruments(config_dir / "instruments.yaml")
        self.profiles = load_profiles(config_dir / "profiles.yaml")
        self.bus = EventBus()
        self.runner = JobRunner(store, self.bus)
        self.config_path = config_dir / "yourtradinghelp.yaml"
        self._llm: LLMRouter | None = None
        self._dispatcher: Dispatcher | None = None
        self.transport: Transport | None = None  # tests inject a fake; None = real HTTP
        self.env: dict[str, str] | None = None  # tests inject; None = os.environ
        self.mode: str = cfg.app.mode
        self.keychain: Any = None  # tests inject a SecretStore; None = the OS keychain (desktop)

    @property
    def llm(self) -> LLMRouter:
        if self._llm is None:
            self._llm = make_router(
                self.cfg, self.config_dir, self.store, env=self.env, transport=self.transport
            )
        return self._llm

    @property
    def dispatcher(self) -> Dispatcher:
        if self._dispatcher is None:
            chans, notes = build_channels(
                self.cfg.alerts,
                os.environ if self.env is None else self.env,
                self.transport or UrllibTransport(),
            )
            for n in notes:
                log.warning(n)
            self._dispatcher = Dispatcher(self.store, chans, self.bus.publish)
        return self._dispatcher

    def fetch_bars(self, syms: list[str], timeframe: str, progress: Any = None) -> None:
        from yourtradinghelp import cli

        for i, sym in enumerate(syms):  # one at a time so the job shows progress (D168)
            if progress is not None and self.cfg.data.auto_fetch:
                progress(i / len(syms), f"downloading market data: {sym}")
            cli.fetch_before_scan(
                self.store, self.cfg, self.instruments, [sym], timeframe, log.info
            )

    def run_pipeline(
        self, pr: Any, syms: list[str], now: datetime, *, explain: bool, progress: Any = None
    ) -> Any:
        self.fetch_bars(syms, pr.timeframe, progress)
        return run_pipeline(
            self.store,
            self.cfg,
            pr,
            llm=self.llm if explain else None,
            dispatcher=self.dispatcher,
            symbols=syms,
            now=now,
            emit=self.bus.publish,
            progress=progress,
            explain=explain,
        )

    @property
    def sources(self) -> list[str]:
        return [s for s in (self.cfg.data.primary, self.cfg.data.fallback) if s]

    def profile(self, pid: str | None) -> Any:
        pid = pid or self.cfg.profiles.active[0]
        if pid not in self.profiles:
            raise HTTPException(404, f"unknown profile {pid!r}")
        return self.profiles[pid]


def _clean(v: Any) -> Any:
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_clean(x) for x in v]
    return v


def _ts(v: Any) -> str:
    return pd.Timestamp(v).strftime("%Y-%m-%dT%H:%M:%SZ")


def _dt(d: date | None, end: bool = False) -> datetime | None:
    if d is None:
        return None
    return (
        datetime(d.year, d.month, d.day, 23, 59, 59, tzinfo=UTC)
        if end
        else datetime(d.year, d.month, d.day, tzinfo=UTC)
    )


def create_app(
    data_dir: Path,
    config_path: Path,
    *,
    token: str | None = None,
    port: int = 8000,
    allowed_hosts: list[str] | None = None,
    write_cli_token: bool = True,
    scheduler: bool = False,
    load_env_file: bool = False,
    web_dir: Path | None = None,
    mode: str | None = None,
) -> FastAPI:
    run_token = token or secrets.token_urlsafe(32)
    cfg0 = load_config(config_path)
    app_mode = mode or cfg0.app.mode
    origins = [f"http://127.0.0.1:{port}", f"http://localhost:{port}"]
    hosts = allowed_hosts or ["127.0.0.1", "localhost"]
    if app_mode == "desktop":  # the WebView's own origin (spec 8.4; defaults not verified)
        origins = [*(cfg0.app.cors_origins or DESKTOP_ORIGINS), *origins]
    elif app_mode == "hosted":
        env_domain = os.environ.get("DOMAIN")  # the container takes it from Compose
        domain = (cfg0.app.domain or (f"https://{env_domain}" if env_domain else "")).rstrip("/")
        if not domain.startswith("https://"):
            raise HostedStartError("hosted mode needs app.domain set to an https:// address")
        if not load_auth(data_dir).get("password_hash"):
            raise HostedStartError("hosted mode needs a password: run `yth set-password`")
        origins = cfg0.app.cors_origins or [domain]
        hosts = [domain.removeprefix("https://").split(":")[0], *(allowed_hosts or [])]
    astate = AuthState(
        max_attempts=int(cfg0.app.auth.get("max_login_attempts", 5)),
        ttl_s=3600.0 * float(cfg0.app.auth.get("session_hours", 12)),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # type: ignore[no-untyped-def]
        cfg = load_config(config_path)
        if load_env_file:
            load_dotenv(config_path.parent.parent / ".env")  # keys saved by PUT /secrets
        store = Store.open(data_dir, port=port)  # raises EngineBusy when another engine runs
        eng = Engine(store, cfg, config_path.parent, run_token)
        eng.mode = app_mode  # the run mode (--mode), which a saved config cannot change
        eng.bus.bind(asyncio.get_running_loop())
        app.state.engine = eng
        if read_kill_flag(data_dir) is not None and cfg.paper.enabled:
            # a `paper kill` written while no engine could record it: take it now (spec 8.1 step 3)
            from yourtradinghelp.api.routes_w9 import paper_engine

            try:
                pe = paper_engine(eng)
                if pe is not None:
                    pe.recover()
            except Exception:  # noqa: BLE001 - the flag still blocks every order
                log.exception("could not record kill.flag at start")
        sched: Scheduler | None = None
        if scheduler:  # scheduled scans always write briefs and send alerts (spec 3.1)

            def run_due(pr: Any, close: datetime) -> None:
                syms = pr.watchlist or eng.cfg.watchlist
                eng.runner.submit(
                    "scan", {"symbols": syms, "profile": pr.id, "scheduled": True},
                    lambda ctx: _scheduled(pr, syms, ctx),
                )  # fmt: skip

            def _scheduled(pr: Any, syms: list[str], ctx: Any) -> str:
                res = eng.run_pipeline(
                    pr, syms, datetime.now(UTC), explain=True, progress=ctx.progress
                )
                after_scheduled_scan(
                    eng, pr.id, res.scan.scan_id
                )  # paper orders, if the session runs
                return str(res.scan.scan_id)

            sched = Scheduler(store, cfg, eng.profiles, run_due)
            sched.start()
        app.state.scheduler = sched
        if (
            write_cli_token
        ):  # separate CLI token, user-only file (D7); the app token never hits disk
            p = data_dir / "cli.token"
            p.touch()
            make_private(p)  # before the token is written
            p.write_text(run_token, encoding="utf-8")
        try:
            yield
        finally:
            if sched is not None:
                sched.stop()
            eng.runner.shutdown()
            store.close()

    app = FastAPI(title="YourTradingHelp engine", version=__version__, lifespan=lifespan)
    app.state.auth = astate
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-YourTradingHelp-CSRF"],
        allow_credentials=True,
    )

    def engine(request: Request) -> Engine:
        return request.app.state.engine  # type: ignore[no-any-return]

    def auth(
        request: Request,
        authorization: str | None = Header(default=None),
        x_yourtradinghelp_token: str | None = Header(default=None),
    ) -> Engine:
        eng = engine(request)
        supplied = x_yourtradinghelp_token or (
            authorization[7:] if authorization and authorization.startswith("Bearer ") else ""
        )
        # a bearer token is a credential the browser never adds by itself, so it needs no CSRF
        # value; hosted mode has no per-run token for a person to hold, so it takes cookies only
        if (
            app_mode != "hosted"
            and supplied
            and hmac.compare_digest(supplied.encode(), eng.token.encode())
        ):
            return eng
        s = astate.session(request.cookies.get(COOKIE))
        if s is not None:
            if not csrf_ok(request, s):
                raise HTTPException(403, "missing or invalid CSRF value")
            return eng
        raise HTTPException(401, "missing or invalid token", headers={"WWW-Authenticate": "Bearer"})

    E = Depends(auth)

    # ---- unversioned -----------------------------------------------------------------
    @app.get("/health", response_model=Health, tags=["system"])
    def health() -> Health:
        return Health(status="ok", version=__version__)

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        origin = websocket.headers.get("origin")
        eng: Engine = websocket.app.state.engine
        tok = websocket.query_params.get("token", "")
        by_token = app_mode != "hosted" and hmac.compare_digest(tok.encode(), eng.token.encode())
        by_cookie = astate.session(websocket.cookies.get(COOKIE)) is not None
        # hosted mode has no Origin-less clients: a browser always sends one on an upgrade
        if (
            (origin is not None and origin not in origins)
            or (app_mode == "hosted" and origin is None)
            or not (by_token or by_cookie)
        ):
            await websocket.close(code=1008)  # policy violation: bad origin or token
            return
        await websocket.accept()
        topics = [t for t in websocket.query_params.get("topics", "*").split(",") if t]
        sub = eng.bus.subscribe(topics)
        await websocket.send_json(
            {
                "type": "hello",
                "ts": _ts(datetime.now(UTC)),
                "payload": {"version": __version__, "topics": topics},
            }
        )

        async def reader() -> None:
            while True:
                msg = await websocket.receive_json()
                if isinstance(msg, dict) and isinstance(msg.get("subscribe"), list):
                    sub.patterns = [str(x) for x in msg["subscribe"]] or ["*"]

        task = asyncio.create_task(reader())
        try:
            while True:
                getter = asyncio.create_task(sub.queue.get())
                done, _ = await asyncio.wait({getter, task}, return_when=asyncio.FIRST_COMPLETED)
                if task in done:
                    getter.cancel()
                    task.result()  # re-raise a disconnect
                    break
                await websocket.send_json(getter.result())
        except WebSocketDisconnect:
            pass
        finally:
            task.cancel()
            eng.bus.unsubscribe(sub)

    # ---- /api/v1 -----------------------------------------------------------------------
    p = "/api/v1"
    register_agent_routes(app, p, auth)
    register_settings_routes(app, p, auth)
    register_w5_routes(app, p, auth)
    register_w9_routes(app, p, auth)
    register_auth_routes(
        app, p, state=astate, mode=app_mode, data_dir=data_dir,
        run_token=lambda: app.state.engine.token, trust_proxy=cfg0.app.trust_proxy,
    )  # fmt: skip

    def tell_owner(text: str) -> None:
        for ch in app.state.engine.dispatcher.channels:
            try:
                ch.send(text)
            except Exception as e:  # an alert channel failing must not break login
                log.warning("lock-out notice not sent: %s", type(e).__name__)

    astate.notify = tell_owner

    @app.get(f"{p}/status", tags=["system"])
    def status(eng: Engine = E) -> dict[str, Any]:
        fresh: dict[str, Any] = {}
        for sym in eng.cfg.watchlist:
            r = eng.store.query_one(
                "SELECT max(close_ts), count(*) FROM bars WHERE symbol=? AND timeframe='1d' AND is_final",
                [sym],
            )
            fresh[sym] = {
                "last_close_ts": _ts(r[0]) if r and r[0] is not None else None,
                "bars": int(r[1]) if r else 0,
            }
        return {
            "version": __version__,
            "mode": eng.mode,
            "provider": eng.cfg.data.primary,
            "fallback": eng.cfg.data.fallback,
            "paper": {"enabled": eng.cfg.paper.enabled},
            "data": fresh,
        }

    @app.get(f"{p}/bars/{{symbol}}", tags=["data"])
    def bars(symbol: str, tf: str = "1d", from_: date | None = Query(None, alias="from"), to: date | None = None,
             limit: int = Query(5000, ge=1, le=BARS_PAGE_MAX), offset: int = Query(0, ge=0), eng: Engine = E) -> dict[str, Any]:  # fmt: skip
        df = eng.store.read_bars(
            symbol, tf, start=_dt(from_), end=_dt(to, True), sources=eng.sources, final_only=True
        )
        if df.empty:
            raise HTTPException(404, f"no bars for {symbol} {tf}")
        total = len(df)
        page = df.iloc[offset : offset + limit]
        rows = [
            {"ts": _ts(i), "close_ts": _ts(r.close_ts), "open": r.open, "high": r.high, "low": r.low, "close": r.close, "adj_close": r.adj_close, "volume": r.volume}
            for i, r in page.iterrows()
        ]  # fmt: skip
        return {
            "symbol": symbol,
            "timeframe": tf,
            "source": str(df["source"].iloc[0]),
            "total": total,
            "offset": offset,
            "bars": _clean(rows),
        }

    @app.get(f"{p}/indicators/catalog", tags=["data"])
    def indicator_catalog(
        pack: str | None = None, category: str | None = None, eng: Engine = E
    ) -> list[dict[str, Any]]:
        return [_indicator_meta(c) for c in list_indicators(pack, category)]

    @app.get(f"{p}/indicators/redundancy", tags=["data"])
    def redundancy(
        symbol: str, threshold: float = Query(0.85, gt=0, le=1), eng: Engine = E
    ) -> dict[str, Any]:
        df = _bars_or_404(eng, symbol)
        rep = redundancy_report(indicator_matrix(df, _ctx(eng, symbol, df)), threshold)
        return {"symbol": symbol, **rep.as_dict()}

    @app.get(f"{p}/indicators/{{symbol}}", tags=["data"])
    def indicators(symbol: str, ids: str, tf: str = "1d", from_: date | None = Query(None, alias="from"), to: date | None = None, profile: str | None = None, eng: Engine = E) -> dict[str, Any]:  # fmt: skip
        df = _bars_or_404(eng, symbol, tf)
        ctx = _ctx(eng, symbol, df, tf, profile)
        out: dict[str, Any] = {}
        for spec in [s for s in ids.split(",") if s.strip()]:
            iid, *vals = spec.strip().split(":")
            try:
                cls_ = {c.id: c for c in list_indicators()}[iid]
            except KeyError:
                raise HTTPException(404, f"unknown indicator {iid!r}") from None
            fields = list(cls_.params_model.model_fields)
            try:
                ind = get_indicator(iid, **dict(zip(fields, vals, strict=False)))
                res = ind.run(df, ctx)
            except (ValueError, IndicatorError) as e:
                raise HTTPException(422, f"{spec}: {e}") from e
            lo, hi = _dt(from_), _dt(to, True)
            if lo is not None:
                res = res[res.index >= pd.Timestamp(lo)]
            if hi is not None:
                res = res[res.index <= pd.Timestamp(hi)]
            out[ind.key] = {
                "meta": _indicator_meta(cls_), "warmup": ind.warmup(),
                "ts": [_ts(i) for i in res.index],
                "series": {c: [None if pd.isna(v) else float(v) for v in res[c]] for c in res.columns},
            }  # fmt: skip
        return {"symbol": symbol, "timeframe": tf, "indicators": out}

    @app.get(f"{p}/sessions/{{symbol}}", tags=["data"])
    def sessions(
        symbol: str,
        tf: str = "1d",
        from_: date | None = Query(None, alias="from"),
        to: date | None = None,
        profile: str | None = None,
        eng: Engine = E,
    ) -> dict[str, Any]:
        """Session windows for chart shading (spec 8.3 day 34): the exchange's regular session
        for stocks and futures, the Tokyo, London and New York windows for FX and crypto. Only
        days that have bars are returned (at most 400)."""
        from yourtradinghelp.core import clock

        df = _bars_or_404(eng, symbol, tf)
        if from_ is not None:
            df = df[df.index >= pd.Timestamp(from_, tz="UTC")]
        if to is not None:
            df = df[df.index < pd.Timestamp(to, tz="UTC") + pd.Timedelta(days=1)]
        inst = eng.instruments.get(symbol)
        cal = inst.calendar if inst else eng.profile(profile).calendar
        days = sorted({t.date() for t in df.index})[-400:]
        out: list[dict[str, str]] = []
        for d in days:
            if cal in ("xnys", "cme_globex"):
                if clock.is_session_day(cal, d):
                    o, c = clock.daily_bounds(cal, d)
                    out.append({"name": "regular", "start": _ts(o), "end": _ts(c)})
            else:
                for name, sc in eng.cfg.sessions.items():
                    o, c = clock.session_window_utc(sc, d)
                    out.append({"name": name, "start": _ts(o), "end": _ts(c)})
        return {"symbol": symbol, "calendar": cal, "timeframe": tf, "sessions": out}

    @app.get(f"{p}/profiles", tags=["config"])
    def profiles(eng: Engine = E) -> list[dict[str, Any]]:
        return [
            {**pr.model_dump(), "active": pid in eng.cfg.profiles.active}
            for pid, pr in eng.profiles.items()
        ]

    @app.get(f"{p}/watchlist", tags=["config"])
    def watchlist(eng: Engine = E) -> dict[str, Any]:
        return {
            "watchlist": eng.cfg.watchlist,
            "instruments": {s: i.model_dump() for s, i in eng.instruments.items()},
        }

    @app.get(f"{p}/strategies", tags=["strategies"])
    def strategies(eng: Engine = E) -> list[dict[str, Any]]:
        return [
            {
                "id": c.id,
                "family": c.family,
                "key": c().key,
                "params": {
                    k: {"default": f.default, "type": str(f.annotation)}
                    for k, f in c.params_model.model_fields.items()
                },
                "styles": sorted(c.styles),
                "asset_classes": sorted(c.asset_classes),
                "regime_affinity": c.regime_affinity,
                "trainable": c().is_trainable(),
                "timeframe": c.timeframe,
            }  # fmt: skip
            for c in list_strategies()
        ]

    @app.get(f"{p}/signals/{{symbol}}", tags=["signals"])
    def signal(
        symbol: str,
        date_: date | None = Query(None, alias="date"),
        profile: str | None = None,
        eng: Engine = E,
    ) -> dict[str, Any]:
        pr = eng.profile(profile)
        sql = "SELECT * FROM ensemble_signals WHERE profile_id=? AND symbol=?"
        args: list[Any] = [pr.id, symbol]
        if date_ is not None:
            sql += " AND ts < ?"
            args.append(datetime(date_.year, date_.month, date_.day) + pd.Timedelta(days=1))
        df = eng.store.query_df(sql + " ORDER BY ts DESC LIMIT 1", args)
        if df.empty:
            raise HTTPException(404, f"no signal for {symbol} in profile {pr.id}")
        return _ensemble_json(eng, df.iloc[0])

    @app.get(f"{p}/signals", tags=["signals"])
    def signals(profile: str | None = None, eng: Engine = E) -> dict[str, Any]:
        pr = eng.profile(profile)
        df = eng.store.query_df(
            "SELECT * FROM ensemble_signals WHERE profile_id=? QUALIFY row_number() OVER (PARTITION BY symbol ORDER BY ts DESC) = 1 ORDER BY symbol",
            [pr.id],
        )
        rows = []
        for _, r in df.iterrows():
            prev = eng.store.previous_ensemble_action(
                pr.id, str(r["symbol"]), pd.Timestamp(r["ts"]).to_pydatetime().replace(tzinfo=UTC)
            )
            rows.append(
                {
                    **_ensemble_json(eng, r, votes=False),
                    "previous_action": prev,
                    "changed": prev is not None and prev != r["action"],
                }
            )
        return {"profile": pr.id, "signals": rows}

    @app.post(f"{p}/scan", status_code=202, response_model=JobRef, tags=["jobs"])
    def post_scan(body: ScanRequest, eng: Engine = E) -> JobRef:
        pr = eng.profile(body.profile)
        syms = body.symbols or pr.watchlist or eng.cfg.watchlist
        now = datetime.now(UTC)
        plan = planned_scan_id(eng.store, eng.cfg, pr, syms, now)
        if plan is None and not eng.cfg.data.auto_fetch:
            raise HTTPException(409, "no symbol has enough final bars; run: yth fetch")

        def job(ctx: JobContext) -> str:
            res = eng.run_pipeline(pr, syms, now, explain=body.explain, progress=ctx.progress)
            return str(res.scan.scan_id)

        jid = eng.runner.submit("scan", {"symbols": syms, "profile": pr.id}, job)
        note = (
            "market data is downloaded first; a newer bar moves the scan, so the finished job's "
            "result_ref is the scan id"
            if eng.cfg.data.auto_fetch
            else None
        )
        return JobRef(job_id=jid, scan_id=plan[0] if plan else None, note=note)

    @app.get(f"{p}/scans/{{scan_id}}", tags=["jobs"])
    def get_scan(scan_id: str, eng: Engine = E) -> dict[str, Any]:
        df = eng.store.query_df("SELECT * FROM scans WHERE scan_id=?", [scan_id])
        if df.empty:
            raise HTTPException(404, "unknown scan")
        r = df.iloc[0]
        ens = eng.store.query_df(
            "SELECT * FROM ensemble_signals WHERE scan_id=? ORDER BY symbol", [scan_id]
        )
        payload: dict[str, Any] = {
            "scan_id": scan_id, "profile_id": r["profile_id"], "status": r["status"], "bar_close_ts": _ts(r["bar_close_ts"]),
            "symbols": str(r["symbols"]).split(",") if r["symbols"] else [], "code_version": r["code_version"], "config_hash": r["config_hash"], "bars_hash": r["bars_hash"],
            "signals": [_ensemble_json(eng, x) for _, x in ens.iterrows()],
        }  # fmt: skip
        cleaned: dict[str, Any] = _clean(payload)
        return cleaned

    @app.post(f"{p}/backtest", status_code=202, response_model=JobRef, tags=["jobs"])
    def post_backtest(body: BacktestRequest, eng: Engine = E) -> JobRef:
        pr = eng.profile(body.profile)
        try:
            strats = [get_strategy(k) for k in body.strategy_keys]
        except StrategyError as e:
            raise HTTPException(422, str(e)) from e
        stored = eng.store.query_one("SELECT 1 FROM bars WHERE symbol=? LIMIT 1", [body.symbol])
        if stored is None and not eng.cfg.data.auto_fetch:
            raise HTTPException(404, f"no bars for {body.symbol}")

        def job(ctx: JobContext) -> str:
            eng.fetch_bars([body.symbol], pr.timeframe, ctx.progress)  # like a scan (D166, D168)
            ids: list[str] = []
            for n, s in enumerate(strats):
                ctx.progress(n / len(strats), f"backtest {s.key}")
                runs = run_symbol(
                    eng.store,
                    eng.cfg,
                    pr,
                    s,
                    body.symbol,
                    start=body.start,
                    end=body.end,
                    instrument=eng.instruments.get(body.symbol),
                )
                ids += [r.result.run_id for r in runs.values()]
            return ",".join(ids)

        jid = eng.runner.submit("backtest", body.model_dump(mode="json"), job)
        return JobRef(
            job_id=jid,
            note="run ids are in the finished job's result_ref (they depend on the data hash)",
        )

    @app.post(f"{p}/fetch", tags=["jobs"])
    def post_fetch(body: FetchRequest, eng: Engine = E) -> dict[str, Any]:
        """Incremental bar download in the engine, answered when done (what `yth fetch`
        sends while the engine runs). Not a job: the jobs table has no `fetch` kind."""
        from yourtradinghelp.cli import fetch_symbols

        lines: list[str] = []
        failed = fetch_symbols(
            eng.store, eng.cfg, eng.instruments, body.symbols or eng.cfg.watchlist, body.source,
            body.timeframe, body.drop_invalid, lines.append,
        )  # fmt: skip
        return {"failed": failed, "lines": lines}

    @app.get(f"{p}/backtest/{{run_id}}", tags=["jobs"])
    def get_backtest(run_id: str, eng: Engine = E) -> dict[str, Any]:
        row = stored_run(eng.store, run_id)
        if row is None:
            raise HTTPException(404, "unknown run")
        return _clean(row)  # type: ignore[no-any-return]

    @app.get(f"{p}/leaderboard", tags=["jobs"])
    def leaderboard(
        symbol: str | None = None, profile: str | None = None, eng: Engine = E
    ) -> dict[str, Any]:
        pr = eng.profile(profile)
        sql = "SELECT * FROM backtest_runs WHERE profile_id=? AND slice='oos'"
        args: list[Any] = [pr.id]
        if symbol:
            sql += " AND symbol=?"
            args.append(symbol)
        df = eng.store.query_df(sql, args)
        rows = []
        for _, r in df.iterrows():
            m = json.loads(r["metrics"])
            years = max((pd.Timestamp(r["end"]) - pd.Timestamp(r["start"])).days / 365.25, 1e-9)
            rows.append({
                "run_id": r["run_id"], "symbol": r["symbol"], "strategy_key": r["strategy_key"], "sharpe": m.get("sharpe"), "cagr": m.get("cagr"),
                "max_drawdown": m.get("max_drawdown"), "excess_cagr": m.get("excess_cagr"), "n_trades": int(r["n_trades"]),
                "insufficient_evidence": int(r["n_trades"]) < 30, "oos_consumed": bool(json.loads(r["params"]).get("oos_consumed")),
                "sharpe_se": 1.0 / np.sqrt(years), "start": str(r["start"])[:10], "end": str(r["end"])[:10],
            })  # fmt: skip
        rows.sort(key=lambda x: (x["sharpe"] is None, -(x["sharpe"] or 0.0)))
        n = len(rows)
        warn = None
        if n > 1:
            se = float(np.mean([x["sharpe_se"] for x in rows]))
            warn = {"trials": n, "expected_best_of_n_sharpe": float(np.sqrt(2 * np.log(n)) * se)}
        # bootstrap interval, Deflated Sharpe, PBO and the trust badge (spec 6.5, stats.py)
        from yourtradinghelp.backtest.leaderboard import compute_stat_checks

        checks: dict[str, dict[str, Any]] = {}
        for sym in sorted({x["symbol"] for x in rows}):
            checks |= compute_stat_checks(
                eng.store, pr.id, sym,
                for_instrument(pr, eng.instruments.get(sym)).periods_per_year, eng.cfg.backtest.stats,
            )  # fmt: skip
        for x in rows:
            st = checks.get(x["run_id"], {})
            for k in ("ci_low", "ci_high", "cagr_ci_low", "cagr_ci_high", "dsr", "pbo", "n_trials"):
                x[k] = st.get(k)
            x["badge"] = st.get("badge", "not computed")
            x["badge_reasons"] = st.get("badge_reasons", [])
        badges = {
            b: sum(1 for x in rows if x["badge"] == b)
            for b in ("robust", "not robust", "insufficient evidence")
        }
        return {"profile": pr.id, "rows": _clean(rows), "multiple_testing": warn, "badges": badges}

    @app.get(f"{p}/regime/{{symbol}}", tags=["signals"])
    def regime(
        symbol: str, method: str = "rules", limit: int = Query(250, ge=1, le=5000), eng: Engine = E
    ) -> dict[str, Any]:
        if method not in ("rules", "hmm"):
            raise HTTPException(422, "method must be rules or hmm")
        df = _bars_or_404(eng, symbol)
        probs = None
        if method == "hmm":
            from yourtradinghelp.ensemble.regime_hmm import detect_regime_hmm

            full, pr = detect_regime_hmm(df)
            r, probs = full.tail(limit), pr.tail(limit)
        else:
            r = detect_regime(df).tail(limit)
        out: dict[str, Any] = {
            "symbol": symbol,
            "method": method,
            "current": str(r.iloc[-1]),
            "series": [{"ts": _ts(i), "regime": str(v)} for i, v in r.items()],
        }
        if probs is not None:
            out["probabilities"] = {k: round(float(v), 4) for k, v in probs.iloc[-1].items()}
        return out

    @app.get(f"{p}/pairs", tags=["signals"])
    def pairs(profile: str | None = None, eng: Engine = E) -> dict[str, Any]:
        """Pair candidates and their latest screen results (spec 8.2)."""
        pr = eng.profile(profile)
        df = eng.store.query_df("SELECT * FROM pairs WHERE profile_id=? ORDER BY pair_id", [pr.id])
        return {
            "profile": pr.id,
            "pairs": json.loads(df.to_json(orient="records", date_format="iso")),
        }

    @app.get(f"{p}/jobs/{{job_id}}", tags=["jobs"])
    def job_status(job_id: str, eng: Engine = E) -> dict[str, Any]:
        j = eng.runner.get(job_id)
        if j is None:
            raise HTTPException(404, "unknown job")
        return j

    @app.delete(f"{p}/jobs/{{job_id}}", status_code=202, tags=["jobs"])
    def cancel_job(job_id: str, eng: Engine = E) -> dict[str, Any]:
        if eng.runner.get(job_id) is None:
            raise HTTPException(404, "unknown job")
        if not eng.runner.cancel(job_id):
            raise HTTPException(409, "job is not running")
        return {"job_id": job_id, "cancelling": True}

    @app.get(f"{p}/settings", tags=["config"])
    def settings(eng: Engine = E) -> dict[str, Any]:
        return eng.cfg.model_dump(
            mode="json"
        )  # config holds no secrets (refused at load); PUT arrives later

    @app.get(f"{p}/secrets/status", tags=["config"])
    def secrets_status(eng: Engine = E) -> dict[str, bool]:
        env = os.environ if eng.env is None else eng.env
        names = SECRET_NAMES + [  # custom providers' keys are set through the same route
            p.key_env for p in eng.cfg.llm.providers if p.key_env and p.key_env not in SECRET_NAMES
        ]
        return {n: bool(env.get(n)) for n in names}  # which keys are set, never their values

    def _bars_or_404(eng: Engine, symbol: str, tf: str = "1d") -> pd.DataFrame:
        df = eng.store.read_bars(
            symbol, tf, sources=eng.sources, final_only=True, adjusted=eng.cfg.data.use_adjusted
        )
        if df.empty:
            raise HTTPException(404, f"no bars for {symbol} {tf}")
        return df

    def _ctx(
        eng: Engine, symbol: str, df: pd.DataFrame, tf: str = "1d", profile: str | None = None
    ) -> IndicatorContext:
        """The same context a backtest or scan gets (calendar, sessions, benchmark, stored
        series, universe), for the profile that lists the symbol, else the default one."""
        if profile:
            pr = eng.profile(profile)
        else:
            pr = next((x for x in eng.profiles.values() if symbol in x.watchlist), None)
            pr = pr or eng.profile(None)
        pr = pr.model_copy(update={"timeframe": tf})
        c = build_indicator_context(
            eng.store, eng.cfg, pr, symbol, df, instrument=eng.instruments.get(symbol)
        )
        if c.benchmark is None and symbol == "SPY":  # charting SPY against itself, as before
            c.benchmark = df
        return c

    def _ensemble_json(eng: Engine, r: pd.Series, votes: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "symbol": r["symbol"], "ts": _ts(r["ts"]), "timeframe": r["timeframe"], "profile_id": r["profile_id"], "action": r["action"],
            "score": float(r["score"]), "confidence": float(r["confidence"]), "regime": r["regime"], "weights": json.loads(r["weights"]), "scan_id": r["scan_id"],
        }  # fmt: skip
        if votes:
            v = eng.store.query_df(
                "SELECT * FROM signals WHERE scan_id=? AND symbol=? AND profile_id=? ORDER BY strategy_key",
                [r["scan_id"], r["symbol"], r["profile_id"]],
            )
            out["votes"] = [
                {"strategy_key": x["strategy_key"], "family": x["family"], "action": x["action"], "confidence": float(x["confidence"]), "reason": x["reason"], "evidence": json.loads(x["evidence"]), "ts": _ts(x["ts"]),
                 "counted": counted(x["strategy_key"], x["action"], float(x["confidence"]))}
                for _, x in v.iterrows()
            ]  # fmt: skip
        return _clean(out)  # type: ignore[no-any-return]

    if web_dir is not None:  # `yth ui`: the engine serves the built app (local and desktop)
        from yourtradinghelp.api.static import mount_web

        mount_web(app, web_dir)
    return app


def _indicator_meta(c: Any) -> dict[str, Any]:
    return {
        "id": c.id, "pack": c.pack, "category": c.category, "causal": c.causal, "outputs": list(c.outputs), "reference": c.reference,
        "params": {k: f.default for k, f in c.params_model.model_fields.items()}, "inputs": sorted(c.inputs), "source": "yourtradinghelp (own numpy/pandas implementation)",
    }  # fmt: skip


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()[:16]


__all__ = [
    "BacktestRequest",
    "Engine",
    "ScanRequest",
    "create_app",
    "token_hash",
    "ConfigError",
    "EngineBusy",
    "NoDataError",
]
