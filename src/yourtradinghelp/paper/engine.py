"""Paper-trading engine (spec 6.10): order lifecycle, limits, kill switch, reconciliation.

Safety order of every send (`_send`): session running, no kill (database row or `kill.flag`,
read again before each order), profile allowed -> write-ahead `pending` row -> look the id up
at the broker -> submit -> a 422 duplicate counts as success -> `sent`. After a crash the
engine reconciles with the broker before sending anything (`recover`).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from yourtradinghelp.core import clock
from yourtradinghelp.data.store import naive_utc
from yourtradinghelp.paper import orders as po
from yourtradinghelp.paper.guard import config_problems, paper_allowed
from yourtradinghelp.paper.reconcile import Mismatch, compare
from yourtradinghelp.paper.state import ACCOUNT, PaperState, read_kill_flag
from yourtradinghelp.paper.types import (
    Broker,
    BrokerError,
    BrokerOrder,
    DuplicateClientOrderId,
    OrderRejected,
    OrderRequest,
    PaperGuardError,
)
from yourtradinghelp.portfolio.plan import load_plan

log = logging.getLogger(__name__)
Notify = Callable[[str], None]
Emit = Callable[[str, dict[str, Any]], object]
ALERT_EVERY_S = 300  # an unreachable broker while flattening alerts every 5 minutes


def _utc(x: Any) -> datetime:
    t = pd.Timestamp(x)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.to_pydatetime()


class PaperEngine:
    def __init__(
        self, store: Any, cfg: Any, profiles: dict[str, Any], broker: Broker, data_dir: Path, *,
        notify: Notify | None = None, emit: Emit | None = None,
        sleep: Callable[[float], None] = time.sleep, flatten_attempts: int = 5,
    ) -> None:  # fmt: skip
        self.store, self.cfg, self.profiles, self.broker = store, cfg, profiles, broker
        self.data_dir = Path(data_dir)
        self.state = PaperState(store, self.data_dir, broker.name)
        self._notify = notify or (lambda _t: None)
        self._emit = emit or (lambda _t, _p: None)
        self._sleep, self._flatten_attempts = sleep, flatten_attempts
        self.running = False
        self.last_flatten_ok = True
        self._last_alert = 0.0

    # ---- session ------------------------------------------------------------------------
    @property
    def paper_profiles(self) -> list[Any]:
        return [p for p in self.profiles.values() if paper_allowed(self.cfg, p) is None]

    def start(self, now: datetime | None = None) -> None:
        if not self.cfg.paper.enabled:
            raise PaperGuardError("paper trading is off (paper.enabled: false)")
        if self.cfg.paper.broker != self.broker.name:
            raise PaperGuardError(
                f"the config says broker {self.cfg.paper.broker!r}, this one is {self.broker.name!r}"
            )
        bad = config_problems(self.cfg.paper)
        if bad:
            raise PaperGuardError("; ".join(bad))
        self.recover(now)
        if self.state.is_tripped():
            raise PaperGuardError(
                f"the kill switch is tripped ({self.state.reason()}): reset it first"
            )
        if not self.paper_profiles:
            raise PaperGuardError("no profile is enabled for paper trading")
        self.running = True

    def stop(self) -> None:
        self.running = False

    def may_send(self, profile: Any) -> str | None:
        """None when an order of `profile` may go out right now, else why not."""
        if not self.running:
            return "the paper session is not started"
        why = paper_allowed(self.cfg, profile)
        if why:
            return why
        if self.state.is_tripped(profile.id):
            return f"the kill switch is tripped ({self.state.reason()})"
        return None

    # ---- crash recovery -----------------------------------------------------------------
    def recover(self, now: datetime | None = None) -> None:
        """At start: take a kill from `kill.flag`, finish an interrupted flatten, then reconcile
        with the broker before anything is sent."""
        flag = read_kill_flag(self.data_dir)
        row = self.state._row(ACCOUNT)
        if flag is not None and not (row and row[0]):
            self.state.trip(
                f"kill.flag: {flag.get('reason', '')}", [p.id for p in self.paper_profiles]
            )
        if self.state.is_tripped():
            self.finish_kill()
        try:
            self.adopt_pending()
        except BrokerError as e:
            self._broker_error(e)

    # ---- order rows ---------------------------------------------------------------------
    def _rows(self, where: str, args: list[Any]) -> pd.DataFrame:
        df: pd.DataFrame = self.store.query_df(
            f"SELECT * FROM paper_orders WHERE broker=? AND {where} ORDER BY seq, order_id",
            [self.broker.name, *args],
        )
        return df

    def _set(self, coid: str, **f: Any) -> None:
        sets = ", ".join(f"{k}=?" for k in f)
        self.store.execute(
            f"UPDATE paper_orders SET {sets} WHERE client_order_id=?", [*f.values(), coid]
        )

    def _held(self, profile_id: str) -> dict[str, float]:
        df = self.store.query_df(
            "SELECT symbol, qty FROM paper_positions WHERE broker=? AND profile_id=?",
            [self.broker.name, profile_id],
        )
        return {str(r.symbol): float(r.qty) for r in df.itertuples() if abs(r.qty) > 1e-12}

    def _orders_today(self, now: datetime) -> int:
        r = self.store.query_one(
            "SELECT count(*) FROM paper_orders WHERE broker=? AND status != 'stale' "
            "AND CAST(submitted_at AS DATE)=?",
            [self.broker.name, now.astimezone(UTC).date()],
        )
        return int(r[0]) if r else 0

    # ---- broker errors ------------------------------------------------------------------
    def _broker_error(self, e: Exception) -> None:
        n = self.state.broker_errors() + 1
        self.state.set_errors(n)
        self.state.event("broker_error", {"error": str(e), "consecutive": n})
        limit = self.cfg.paper.limits.max_broker_errors
        if limit and n >= limit and not self.state.is_tripped():
            self.kill(f"{n} consecutive broker errors (limit {limit}): {e}")

    def _broker_ok(self) -> None:
        if self.state.broker_errors():
            self.state.set_errors(0)

    # ---- sending ------------------------------------------------------------------------
    def after_scan(
        self, profile_id: str, scan_id: str, now: datetime | None = None
    ) -> dict[str, Any]:
        """Turn the scan's portfolio plan into orders and send them."""
        now = now or datetime.now(UTC)
        profile = self.profiles[profile_id]
        why = self.may_send(profile)
        if why:
            return {"sent": 0, "skipped": why}
        if self.data_stale(profile, now):
            self.state.event("stale_data", {"profile": profile_id})
            self.kill(f"stale data for profile {profile_id}")
            return {"sent": 0, "skipped": "stale data: kill switch tripped"}
        if not self._rows("profile_id=? AND scan_id=?", [profile_id, scan_id]).empty:
            return {"sent": self.resend_pending(profile_id, scan_id), "skipped": "rerun"}
        plan = load_plan(self.store, profile_id, scan_id)
        if plan is None:
            return {"sent": 0, "skipped": "no portfolio plan for this scan"}
        self.sync(now)
        if self.state.is_tripped(profile_id):
            return {"sent": 0, "skipped": "the kill switch tripped during sync"}
        sr = self.store.query_one("SELECT bar_close_ts FROM scans WHERE scan_id=?", [scan_id])
        close = _utc(sr[0]) if sr else _utc(plan.ts)
        syms = [s for s in (profile.watchlist or self.cfg.watchlist)]
        prices = self._closes(profile, syms, close)
        n_profiles = max(len(self.paper_profiles), 1)
        try:
            equity = self.broker.account().equity / n_profiles
            self._broker_ok()
        except BrokerError as e:
            self._broker_error(e)
            return {"sent": 0, "skipped": f"broker unreachable: {e}"}
        held = self._held(profile_id)
        planned = po.generate_orders(
            plan.weights, held, prices, equity, watchlist=syms, asset_class=profile.asset_class,
            allow_short=profile.allow_short,
        )  # fmt: skip
        lim = self.cfg.paper.limits
        after = {s for s in set(held) | {o.symbol for o in planned}}
        for o in planned:
            q = held.get(o.symbol, 0.0) + (o.qty if o.side == "buy" else -o.qty)
            if abs(q) < 1e-12:
                after.discard(o.symbol)
        if self._orders_today(now) + len(planned) > lim.max_orders_per_day:
            return self._limit_hit(
                f"daily order limit {lim.max_orders_per_day}: {len(planned)} orders planned"
            )
        if len(after) > lim.max_open_positions:
            return self._limit_hit(
                f"max open positions {lim.max_open_positions}: plan has {len(after)}"
            )
        stale = po.is_stale(profile, close, now)
        for o in planned:  # write-ahead: every row exists before anything is sent
            coid = po.client_order_id(profile_id, scan_id, o.symbol, o.side, o.intent, o.seq)
            self.store.execute(
                "INSERT INTO paper_orders (order_id, client_order_id, broker, profile_id, scan_id, "
                "symbol, side, intent, seq, qty, \"type\", limit_px, status, submitted_at, fees) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)",
                [f"po_{coid}", coid, self.broker.name, profile_id, scan_id, o.symbol, o.side,
                 o.intent, o.seq, o.qty, "market", None, "stale" if stale else "pending",
                 naive_utc(now)],
            )  # fmt: skip
        if stale:
            self.state.event("info", {"profile": profile_id, "scan_id": scan_id, "stale": stale})
            return {"sent": 0, "skipped": f"orders are stale: {stale}", "orders": len(planned)}
        sent = self.resend_pending(profile_id, scan_id, not_before=close)
        return {"sent": sent, "orders": len(planned)}

    def _limit_hit(self, why: str) -> dict[str, Any]:
        self.state.event("limit", {"limit": why})
        self.kill(f"limit hit: {why}")
        return {"sent": 0, "skipped": f"limit hit: {why}"}

    def _closes(self, profile: Any, syms: list[str], upto: datetime) -> dict[str, float]:
        out: dict[str, float] = {}
        for s in syms:
            b = self.store.read_bars(s, profile.timeframe, final_only=True)
            if b.empty:
                continue
            b = b[b["close_ts"] <= pd.Timestamp(upto)]
            if len(b):
                out[s] = float(b["close"].iloc[-1])
        return out

    def resend_pending(
        self, profile_id: str, scan_id: str, not_before: datetime | None = None
    ) -> int:
        """Send the rows still `pending` (never adds rows)."""
        rows = self._rows("profile_id=? AND scan_id=? AND status='pending'", [profile_id, scan_id])
        if not_before is None:
            sr = self.store.query_one("SELECT bar_close_ts FROM scans WHERE scan_id=?", [scan_id])
            not_before = _utc(sr[0]) if sr else None
        n = 0
        for r in rows.itertuples():
            if self._send(r, not_before):
                n += 1
        return n

    def _send(self, r: Any, not_before: datetime | None) -> bool:
        profile = self.profiles[str(r.profile_id)]
        coid = str(r.client_order_id)
        why = self.may_send(profile)  # the flag is read again before every single order
        if why:
            return False
        req = OrderRequest(coid, str(r.symbol), str(r.side), float(r.qty), not_before=not_before)
        try:
            existing = self.broker.get_order_by_client_id(coid)
            if existing is None:
                try:
                    existing = self.broker.submit_order(req)
                except DuplicateClientOrderId:  # a retry after a timeout: success, not an error
                    existing = self.broker.get_order_by_client_id(coid)
            self._broker_ok()
        except OrderRejected as e:
            self._set(coid, status="rejected")
            self.state.event(
                "order_rejected", {"coid": coid, "symbol": r.symbol, "reason": e.reason}
            )
            self._notify(f"paper order rejected: {r.side} {r.qty:g} {r.symbol}: {e.reason}")
            return False
        except BrokerError as e:
            self._broker_error(e)
            return False
        if existing is None:
            return False
        if (
            abs(existing.qty - float(r.qty)) > 1e-9
            or existing.side != r.side
            or existing.symbol != r.symbol
        ):
            self.state.event(
                "order_conflict",
                {"coid": coid, "mine": [r.symbol, r.side, float(r.qty)],
                 "broker": [existing.symbol, existing.side, existing.qty]},
            )  # fmt: skip
            self._set(coid, status="sent")  # the broker's order is kept
            return False
        self._set(coid, status="sent")
        self._emit("paper.order", {"client_order_id": coid, "symbol": r.symbol, "side": r.side, "qty": float(r.qty), "profile": r.profile_id})  # fmt: skip
        return True

    def adopt_pending(self) -> int:
        """Crash between send and status: `pending` rows the broker already has become `sent`."""
        n = 0
        for r in self._rows("status='pending'", []).itertuples():
            bo = self.broker.get_order_by_client_id(str(r.client_order_id))
            self._broker_ok()
            if bo is not None:
                self._set(str(r.client_order_id), status="sent")
                n += 1
        return n

    # ---- fills, positions, equity -----------------------------------------------------------
    def _applied(self, coid: str) -> float:
        r = self.store.query_one(
            "SELECT coalesce(sum(CAST(json_extract(detail,'$.qty') AS DOUBLE)),0) FROM paper_events "
            "WHERE \"type\"='fill' AND json_extract_string(detail,'$.coid')=?",
            [coid],
        )
        return float(r[0]) if r else 0.0

    def _move(self, profile_id: str, symbol: str, signed: float, px: float) -> None:
        r = self.store.query_one(
            "SELECT qty, avg_px FROM paper_positions WHERE broker=? AND profile_id=? AND symbol=?",
            [self.broker.name, profile_id, symbol],
        )
        qty, avg = (float(r[0]), float(r[1])) if r else (0.0, 0.0)
        new = qty + signed
        if abs(new) < 1e-9:
            new, avg = 0.0, 0.0
        elif qty == 0 or (qty > 0) == (signed > 0):
            avg = (avg * abs(qty) + px * abs(signed)) / abs(new)
        elif abs(signed) > abs(qty):
            avg = px
        self.store.execute(
            "DELETE FROM paper_positions WHERE broker=? AND profile_id=? AND symbol=?",
            [self.broker.name, profile_id, symbol],
        )
        self.store.execute(
            "INSERT INTO paper_positions VALUES (?,?,?,?,?,?)",
            [self.broker.name, profile_id, symbol, new, avg, naive_utc(datetime.now(UTC))],
        )

    def sync(self, now: datetime | None = None) -> list[Mismatch]:
        """Pull the broker's fills into the engine's records, snapshot equity, check the loss
        limit and reconcile. Returns the mismatches found (the kill switch trips on any)."""
        now = now or datetime.now(UTC)
        if hasattr(self.broker, "process"):  # local broker: fill orders whose next bar opened
            self.broker.process(now)
            self._mark_local(now)
        try:
            borders = {o.client_order_id: o for o in self.broker.list_orders()}
            self._broker_ok()
        except BrokerError as e:
            self._broker_error(e)
            return []
        self._refresh_rows(borders)
        mism = self.reconcile(now)
        self.snapshot_equity(now)
        self.check_daily_loss(now)
        return mism

    def _refresh_rows(self, borders: dict[str, BrokerOrder]) -> bool:
        filled_any = False
        for r in self._rows("status IN ('pending','sent')", []).itertuples():
            coid = str(r.client_order_id)
            bo = borders.get(coid)
            if bo is None:
                continue
            if r.status == "pending":
                self._set(coid, status="sent")
            filled_any |= self._absorb(r, bo)
        return filled_any

    def _absorb(self, r: Any, bo: BrokerOrder) -> bool:
        coid = str(r.client_order_id)
        done = self._applied(coid)
        delta = bo.filled_qty - done
        if delta > 1e-9:
            px = bo.fill_px or 0.0
            signed = delta if r.side == "buy" else -delta
            self._move(str(r.profile_id), str(r.symbol), signed, px)
            self.state.event(
                "fill",
                {"coid": coid, "profile": r.profile_id, "symbol": r.symbol, "side": r.side,
                 "qty": delta, "px": px, "fee": bo.fees},
            )  # fmt: skip
            self._emit("paper.fill", {"client_order_id": coid, "symbol": r.symbol, "side": r.side, "qty": delta, "px": px})  # fmt: skip
        if bo.status == "filled":
            self._set(coid, status="filled", filled_at=naive_utc(bo.filled_at or datetime.now(UTC)),
                      fill_px=bo.fill_px, fees=bo.fees)  # fmt: skip
        elif bo.status in ("cancelled", "rejected"):
            self._set(coid, status=bo.status)
        if delta > 1e-9:
            self._notify(f"paper fill: {r.side} {delta:g} {r.symbol} @ {bo.fill_px}")
        return delta > 1e-9

    def _mark_local(self, now: datetime | None = None) -> None:
        marks: dict[str, float] = {}
        for p in self.profiles.values():
            for s in p.watchlist or self.cfg.watchlist:
                b = self.store.read_bars(s, p.timeframe, final_only=True)
                if b.empty:
                    continue
                if now is not None:
                    b = b[b["close_ts"] <= pd.Timestamp(now)]
                if len(b):
                    marks[s] = float(b["close"].iloc[-1])
        self.broker.set_marks(marks)  # type: ignore[attr-defined]

    def engine_positions(self) -> dict[str, float]:
        df = self.store.query_df(
            "SELECT symbol, sum(qty) q FROM paper_positions WHERE broker=? GROUP BY symbol",
            [self.broker.name],
        )
        return {str(r.symbol): float(r.q) for r in df.itertuples() if abs(r.q) > 1e-12}

    def reconcile(self, now: datetime | None = None, *, trip: bool = True) -> list[Mismatch]:
        try:
            bpos = self.broker.positions()
            bord = {o.client_order_id: o for o in self.broker.list_orders()}
            self._broker_ok()
        except BrokerError as e:
            self._broker_error(e)
            return []
        rows = self._rows("status != 'stale'", [])
        eng_orders = {str(r.client_order_id): str(r.status) for r in rows.itertuples()}
        mism = compare(bpos, self.engine_positions(), bord, eng_orders)
        if mism and trip and not self.state.is_tripped():
            self.state.event("mismatch", {"mismatches": [m.__dict__ for m in mism]})
            self.kill(
                "reconciliation mismatch: " + "; ".join(f"{m.kind} {m.subject}" for m in mism[:3])
            )
        return mism

    def snapshot_equity(self, now: datetime) -> None:
        try:
            eq = self.broker.account().equity
        except BrokerError as e:
            self._broker_error(e)
            return
        day = now.astimezone(UTC).date()
        for pid in (ACCOUNT, *[p.id for p in self.paper_profiles]):
            self.store.execute(
                'DELETE FROM paper_equity WHERE broker=? AND profile_id=? AND "date"=?',
                [self.broker.name, pid, day],
            )
            share = eq if pid == ACCOUNT else eq / max(len(self.paper_profiles), 1)
            self.store.execute(
                'INSERT INTO paper_equity (broker, profile_id, "date", equity) VALUES (?,?,?,?)',
                [self.broker.name, pid, day, share],
            )

    # ---- limits -----------------------------------------------------------------------------
    def start_of_day_equity(self, now: datetime) -> float | None:
        """Equity at the start of the day: the last snapshot of an earlier day (the day starts
        at the session open, 00:00 UTC for crypto; deviation 150)."""
        r = self.store.query_one(
            'SELECT equity FROM paper_equity WHERE broker=? AND profile_id=? AND "date" < ? '
            'ORDER BY "date" DESC LIMIT 1',
            [self.broker.name, ACCOUNT, now.astimezone(UTC).date()],
        )
        return float(r[0]) if r else None

    def check_daily_loss(self, now: datetime) -> bool:
        start = self.start_of_day_equity(now)
        if start is None or start <= 0:
            return False
        try:
            eq = self.broker.account().equity
        except BrokerError:
            return False
        loss = (eq - start) / start
        if loss <= -self.cfg.paper.limits.max_daily_loss and not self.state.is_tripped():
            why = f"daily loss {loss:.2%} reached the limit {self.cfg.paper.limits.max_daily_loss:.2%}"
            self.state.event("limit", {"limit": why})
            self.kill(f"limit hit: {why}")
            return True
        return False

    # ---- stale data -------------------------------------------------------------------------
    def data_stale(self, profile: Any, now: datetime, halted: set[str] | None = None) -> bool:
        """Spec 6.10: at least 2 expected bar closes `c` with `c + grace <= now` and none of the
        non-halted watchlist symbols has a completed bar for them. Weekends, holidays and halts
        do not count; one symbol without a bar is a warning, not a trip."""
        tf = profile.timeframe
        if tf in ("1d", "4h"):
            grace = timedelta(minutes=profile.scan_delay_min or self.cfg.schedule.scan_delay_min)
        else:
            secs = po.TF_SECONDS.get(tf, 86400)
            grace = timedelta(seconds=max(self.cfg.data.finality_s.intraday, secs))
        d0 = now.astimezone(UTC).date()
        closes: list[datetime] = []
        if tf == "1d":
            for d in clock.session_dates(profile.calendar, d0 - timedelta(days=10), d0):
                closes.append(clock.daily_bounds(profile.calendar, d)[1])
        else:
            g = clock.bar_grid(profile.calendar, d0 - timedelta(days=5), d0, tf)
            closes = [t.to_pydatetime() for t in g["close_ts"]]
        overdue = [c for c in closes if c + grace <= now][-2:]
        if len(overdue) < 2:
            return False
        syms = [s for s in (profile.watchlist or self.cfg.watchlist) if s not in (halted or set())]
        if not syms:
            return False
        for c in overdue:
            got = self.store.query_one(
                f"SELECT count(*) FROM bars WHERE timeframe=? AND is_final AND close_ts=? "
                f"AND symbol IN ({','.join('?' * len(syms))})",
                [tf, naive_utc(c), *syms],
            )
            if got and got[0] > 0:
                return False
        return True

    # ---- kill switch ----------------------------------------------------------------------------
    def kill(self, reason: str, *, manual: bool = False) -> dict[str, Any]:
        """`kill_tripped` is written FIRST (database and `kill.flag`); only then are orders
        cancelled and positions flattened, so a crash in between cannot resume trading."""
        if not self.state.is_tripped():
            self.state.trip(reason, [p.id for p in self.paper_profiles])
        else:
            self.state.event("kill", {"reason": reason, "repeat": True})
        for r in self._rows("status='pending'", []).itertuples():
            self._set(str(r.client_order_id), status="cancelled")
        ok = self.finish_kill()
        self._emit("paper.kill", {"reason": reason, "manual": manual, "flattened": ok})
        self._notify(
            f"PAPER KILL SWITCH: {reason}" + ("" if ok else " (flatten not finished, retrying)")
        )
        return {"tripped": True, "reason": reason, "flattened": ok}

    def finish_kill(self) -> bool:
        """Cancel and flatten at the broker, retrying with backoff. Idempotent. When the broker
        stays unreachable it alerts every 5 minutes and returns False; call it again later."""
        for i in range(self._flatten_attempts):
            try:
                self.broker.cancel_all()
                self._refresh_rows({o.client_order_id: o for o in self.broker.list_orders()})
                self.broker.flatten_all()
                if hasattr(self.broker, "process"):
                    self._mark_local()
                self._adopt_broker_positions()
                self._broker_ok_quiet()
                self.last_flatten_ok = True
                return True
            except BrokerError as e:
                self.last_flatten_ok = False
                self.state.event("broker_error", {"during": "flatten", "error": str(e)})
                if time.monotonic() - self._last_alert >= ALERT_EVERY_S or self._last_alert == 0.0:
                    self._last_alert = time.monotonic()
                    self._notify(f"PAPER KILL: cannot reach the broker to flatten ({e}); retrying")
                if i + 1 < self._flatten_attempts:
                    self._sleep(min(2.0**i, 60.0))
        return False

    def _broker_ok_quiet(self) -> None:
        pass  # a successful flatten does not clear the error count: only a reset does

    def _adopt_broker_positions(self) -> None:
        """After a flatten the broker's positions are the truth: bring the engine's ledger to them."""
        bpos = self.broker.positions()
        mine = self.engine_positions()
        for sym in set(mine) | set(bpos):
            diff = (bpos[sym].qty if sym in bpos else 0.0) - mine.get(sym, 0.0)
            if abs(diff) < 1e-9:
                continue
            owner = self.store.query_one(
                "SELECT profile_id FROM paper_positions WHERE broker=? AND symbol=? LIMIT 1",
                [self.broker.name, sym],
            )
            pid = (
                str(owner[0])
                if owner
                else (self.paper_profiles[0].id if self.paper_profiles else ACCOUNT)
            )
            self._move(pid, sym, diff, bpos[sym].avg_px if sym in bpos else 0.0)
            self.state.event("fill", {"coid": f"flatten-{sym}", "profile": pid, "symbol": sym, "side": "flatten", "qty": diff, "px": 0.0, "fee": 0.0})  # fmt: skip

    def reset(self, by: str) -> None:
        """Clear a tripped switch: only when reconciliation passes and the account is flat."""
        if not self.state.is_tripped():
            return
        mism = self.reconcile(trip=False)
        if mism:
            raise PaperGuardError(
                "reset refused: reconciliation fails ("
                + "; ".join(f"{m.kind} {m.subject}" for m in mism[:3])
                + ")"
            )
        if self.broker.positions() or self.broker.list_orders(open_only=True):
            raise PaperGuardError("reset refused: the account is not flat")
        self.state.reset(by, [p.id for p in self.paper_profiles])
        self.state.event("info", {"reset_by": by})

    # ---- read models -----------------------------------------------------------------------------
    def status(self, now: datetime | None = None) -> dict[str, Any]:
        now = now or datetime.now(UTC)
        lim = self.cfg.paper.limits
        acct: dict[str, Any] | None = None
        try:
            a = self.broker.account()
            acct = {"equity": a.equity, "cash": a.cash}
        except BrokerError as e:
            acct = {"error": str(e)}
        start = self.start_of_day_equity(now)
        eq = acct.get("equity") if acct else None
        return {
            "broker": self.broker.name, "enabled": bool(self.cfg.paper.enabled),
            "running": self.running, "tripped": self.state.is_tripped(),
            "kill_reason": self.state.reason(), "broker_errors": self.state.broker_errors(),
            "profiles": [p.id for p in self.paper_profiles], "account": acct,
            "limits": {
                "orders_today": self._orders_today(now), "max_orders_per_day": lim.max_orders_per_day,
                "open_positions": len(self.engine_positions()), "max_open_positions": lim.max_open_positions,
                "daily_loss": ((eq - start) / start) if eq is not None and start else 0.0,
                "max_daily_loss": lim.max_daily_loss, "max_broker_errors": lim.max_broker_errors,
            },
        }  # fmt: skip

    def orders(self, limit: int = 200) -> list[dict[str, Any]]:
        df = self.store.query_df(
            "SELECT * FROM paper_orders WHERE broker=? ORDER BY submitted_at DESC, seq LIMIT ?",
            [self.broker.name, limit],
        )
        out: list[dict[str, Any]] = json.loads(df.to_json(orient="records", date_format="iso"))
        return out

    def positions(self) -> list[dict[str, Any]]:
        df = self.store.query_df(
            "SELECT * FROM paper_positions WHERE broker=? AND abs(qty) > 1e-12 ORDER BY profile_id, symbol",
            [self.broker.name],
        )
        out: list[dict[str, Any]] = json.loads(df.to_json(orient="records", date_format="iso"))
        return out
