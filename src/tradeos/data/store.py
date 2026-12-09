"""DuckDB access layer (spec section 7 and 6.1 Store).

Rules enforced here:
  * One writer: `Store.open` takes the engine file lock first (data/lock.py).
  * Instants are stored as `TIMESTAMP` holding naive UTC and converted at this boundary only.
  * `bars` key is (symbol, timeframe, ts, source); upserts are idempotent.
  * A series is never spliced across sources inside one read window.
  * `backtest_splits` rows are written once and never updated.
  * Jobs left `running` at startup are marked `failed`.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from tradeos.core.ids import canonical_json
from tradeos.core.schemas import Signal
from tradeos.data.lock import EngineBusy, EngineLock

SCHEMA_VERSION = "1"

BAR_COLUMNS = [
    "symbol",
    "timeframe",
    "ts",
    "close_ts",
    "session",
    "source",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "volume_kind",
    "fetched_at",
    "is_final",
]

_SAFE_SOURCE = re.compile(r"^[A-Za-z0-9:_.\-]+$")

_DDL = [
    "CREATE TABLE IF NOT EXISTS meta (key VARCHAR PRIMARY KEY, value VARCHAR)",
    """CREATE TABLE IF NOT EXISTS bars (
        symbol VARCHAR NOT NULL, timeframe VARCHAR NOT NULL, ts TIMESTAMP NOT NULL,
        close_ts TIMESTAMP NOT NULL, session VARCHAR NOT NULL DEFAULT 'regular',
        source VARCHAR NOT NULL, open DOUBLE NOT NULL, high DOUBLE NOT NULL, low DOUBLE NOT NULL,
        close DOUBLE NOT NULL, adj_close DOUBLE, volume DOUBLE NOT NULL,
        volume_kind VARCHAR NOT NULL DEFAULT 'real', fetched_at TIMESTAMP,
        is_final BOOLEAN NOT NULL DEFAULT FALSE,
        PRIMARY KEY (symbol, timeframe, ts, source))""",
    """CREATE TABLE IF NOT EXISTS instruments (
        symbol VARCHAR PRIMARY KEY, asset_class VARCHAR NOT NULL, calendar VARCHAR NOT NULL,
        tick_size DOUBLE, pip_size DOUBLE, contract_size DOUBLE, spread DOUBLE,
        swap_long DOUBLE, swap_short DOUBLE, financing DOUBLE, currency VARCHAR)""",
    """CREATE TABLE IF NOT EXISTS context_series (
        series_id VARCHAR NOT NULL, ts TIMESTAMP NOT NULL, value DOUBLE,
        published_at TIMESTAMP, available_from TIMESTAMP, PRIMARY KEY (series_id, ts))""",
    """CREATE TABLE IF NOT EXISTS corporate_events (
        symbol VARCHAR NOT NULL, event_type VARCHAR NOT NULL, event_ts TIMESTAMP NOT NULL,
        available_from TIMESTAMP, payload JSON, PRIMARY KEY (symbol, event_type, event_ts))""",
    """CREATE TABLE IF NOT EXISTS signals (
        symbol VARCHAR NOT NULL, ts TIMESTAMP NOT NULL, timeframe VARCHAR NOT NULL,
        profile_id VARCHAR NOT NULL, strategy_key VARCHAR NOT NULL, family VARCHAR,
        action VARCHAR NOT NULL, confidence DOUBLE, reason VARCHAR, evidence JSON,
        horizon_days INTEGER, legs JSON, scan_id VARCHAR NOT NULL,
        UNIQUE (profile_id, symbol, timeframe, ts, strategy_key, scan_id))""",
    """CREATE TABLE IF NOT EXISTS ensemble_signals (
        symbol VARCHAR NOT NULL, ts TIMESTAMP NOT NULL, timeframe VARCHAR NOT NULL,
        profile_id VARCHAR NOT NULL, action VARCHAR NOT NULL, score DOUBLE, confidence DOUBLE,
        regime VARCHAR, weights JSON, sizing JSON, scan_id VARCHAR NOT NULL,
        UNIQUE (profile_id, symbol, timeframe, ts, scan_id))""",
    """CREATE TABLE IF NOT EXISTS scans (
        scan_id VARCHAR PRIMARY KEY, profile_id VARCHAR NOT NULL, bar_close_ts TIMESTAMP,
        started_at TIMESTAMP, finished_at TIMESTAMP, symbols VARCHAR, code_version VARCHAR,
        config_hash VARCHAR, bars_hash VARCHAR,
        status VARCHAR NOT NULL CHECK (status IN ('running','done','failed','cancelled')))""",
    """CREATE TABLE IF NOT EXISTS jobs (
        job_id VARCHAR PRIMARY KEY,
        kind VARCHAR NOT NULL CHECK (kind IN ('scan','backtest','brief','robustness','scorecard','eval')),
        params JSON, status VARCHAR NOT NULL, progress DOUBLE, result_ref VARCHAR, error VARCHAR,
        created_at TIMESTAMP, finished_at TIMESTAMP)""",
    """CREATE TABLE IF NOT EXISTS backtest_runs (
        run_id VARCHAR PRIMARY KEY, profile_id VARCHAR, symbol VARCHAR, strategy_key VARCHAR,
        "start" DATE, "end" DATE, params JSON, costs JSON, metrics JSON, benchmark JSON,
        n_trades INTEGER, code_version VARCHAR, config_hash VARCHAR, seed INTEGER,
        slice VARCHAR CHECK (slice IN ('validation','oos','full')), split_date DATE,
        created_at TIMESTAMP)""",
    """CREATE TABLE IF NOT EXISTS backtest_splits (
        profile_id VARCHAR NOT NULL, symbol VARCHAR NOT NULL, family VARCHAR NOT NULL,
        split_date DATE NOT NULL, fraction DOUBLE NOT NULL, created_at TIMESTAMP,
        PRIMARY KEY (profile_id, symbol, family))""",
    """CREATE TABLE IF NOT EXISTS backtest_trades (
        run_id VARCHAR NOT NULL, entry_ts TIMESTAMP NOT NULL, exit_ts TIMESTAMP, side VARCHAR,
        entry_px DOUBLE, exit_px DOUBLE, qty DOUBLE, fees DOUBLE, slippage DOUBLE, pnl DOUBLE,
        exit_reason VARCHAR, PRIMARY KEY (run_id, entry_ts))""",
    """CREATE TABLE IF NOT EXISTS equity_curves (
        run_id VARCHAR NOT NULL, ts TIMESTAMP NOT NULL, equity DOUBLE, benchmark_equity DOUBLE,
        drawdown DOUBLE, PRIMARY KEY (run_id, ts))""",
    """CREATE TABLE IF NOT EXISTS agent_briefs (
        brief_id VARCHAR PRIMARY KEY, symbol VARCHAR, ts TIMESTAMP, profile_id VARCHAR,
        scan_id VARCHAR, provider VARCHAR, prompt_versions JSON, brief JSON,
        agents_called VARCHAR, missing_agents VARCHAR, grounded BOOLEAN, critic_verdict VARCHAR,
        evidence_quality VARCHAR, budget_limited BOOLEAN)""",
    """CREATE TABLE IF NOT EXISTS agent_steps (
        brief_id VARCHAR NOT NULL, agent VARCHAR NOT NULL, alias VARCHAR, provider_id VARCHAR,
        model_requested VARCHAR, model_returned VARCHAR, protocol VARCHAR,
        structured_mode VARCHAR, fallback_from VARCHAR, attempts INTEGER,
        prompt_version VARCHAR, input_tokens BIGINT, cached_tokens BIGINT, output_tokens BIGINT,
        latency_ms BIGINT, cost DOUBLE, currency VARCHAR, status VARCHAR, error_class VARCHAR)""",
    """CREATE TABLE IF NOT EXISTS llm_usage_daily (
        "date" DATE NOT NULL, provider_id VARCHAR NOT NULL, model VARCHAR NOT NULL,
        calls BIGINT, input_tokens BIGINT, output_tokens BIGINT, cost DOUBLE,
        PRIMARY KEY ("date", provider_id, model))""",
    """CREATE TABLE IF NOT EXISTS llm_eval_runs (
        run_id VARCHAR PRIMARY KEY, model VARCHAR, judge_model VARCHAR, prompt_versions JSON,
        metrics JSON, cost DOUBLE, created_at TIMESTAMP)""",
    """CREATE TABLE IF NOT EXISTS macro_snapshots (
        profile_id VARCHAR NOT NULL, scan_id VARCHAR NOT NULL, ts TIMESTAMP, backdrop JSON,
        PRIMARY KEY (profile_id, scan_id))""",
    """CREATE TABLE IF NOT EXISTS news_items (
        item_id VARCHAR PRIMARY KEY, tickers VARCHAR, published_at TIMESTAMP,
        available_from TIMESTAMP, publisher VARCHAR, title VARCHAR, snippet VARCHAR,
        url VARCHAR, sentiment DOUBLE)""",
    """CREATE TABLE IF NOT EXISTS sentiment_daily (
        symbol VARCHAR NOT NULL, "date" DATE NOT NULL, mean_score DOUBLE, count INTEGER,
        ewm_7d DOUBLE, PRIMARY KEY (symbol, "date"))""",
    """CREATE TABLE IF NOT EXISTS alerts_log (
        symbol VARCHAR NOT NULL, ts TIMESTAMP NOT NULL, action VARCHAR NOT NULL,
        channel VARCHAR NOT NULL, sent_at TIMESTAMP, status VARCHAR,
        PRIMARY KEY (symbol, ts, action, channel))""",
    """CREATE TABLE IF NOT EXISTS user_trades (
        symbol VARCHAR, ts TIMESTAMP, side VARCHAR, qty DOUBLE, price DOUBLE, fees DOUBLE,
        raw JSON)""",
    """CREATE TABLE IF NOT EXISTS pairs (
        pair_id VARCHAR PRIMARY KEY, symbol_a VARCHAR, symbol_b VARCHAR, profile_id VARCHAR,
        last_screen_ts TIMESTAMP, coint_p DOUBLE, half_life DOUBLE, beta DOUBLE, status VARCHAR)""",
    """CREATE TABLE IF NOT EXISTS regime_states (
        symbol VARCHAR NOT NULL, ts TIMESTAMP NOT NULL, method VARCHAR NOT NULL,
        label VARCHAR, probabilities JSON, model_version VARCHAR,
        PRIMARY KEY (symbol, ts, method))""",
    """CREATE TABLE IF NOT EXISTS portfolio_plans (
        profile_id VARCHAR NOT NULL, scan_id VARCHAR NOT NULL, ts TIMESTAMP, weights JSON,
        clusters JSON, target_vol DOUBLE, est_vol DOUBLE, gross DOUBLE, net DOUBLE,
        PRIMARY KEY (profile_id, scan_id))""",
    """CREATE TABLE IF NOT EXISTS robustness_runs (
        run_id VARCHAR PRIMARY KEY, strategy_key VARCHAR, grid JSON, sharpe_matrix JSON,
        smoothness DOUBLE, chosen_params JSON)""",
    """CREATE TABLE IF NOT EXISTS stat_checks (
        run_id VARCHAR PRIMARY KEY, strategy_key VARCHAR, ci_low DOUBLE, ci_high DOUBLE,
        dsr DOUBLE, pbo DOUBLE, n_trials INTEGER, badge VARCHAR)""",
    """CREATE TABLE IF NOT EXISTS indicator_scorecard (
        symbol VARCHAR NOT NULL, indicator_id VARCHAR NOT NULL, params_hash VARCHAR NOT NULL,
        horizon INTEGER NOT NULL, ic DOUBLE, hit_rate DOUBLE, stability DOUBLE, uniqueness DOUBLE,
        n_trials INTEGER, computed_at TIMESTAMP, profile_id VARCHAR NOT NULL,
        PRIMARY KEY (symbol, indicator_id, params_hash, horizon, profile_id))""",
    """CREATE TABLE IF NOT EXISTS paper_orders (
        order_id VARCHAR PRIMARY KEY, client_order_id VARCHAR NOT NULL UNIQUE, broker VARCHAR,
        profile_id VARCHAR, scan_id VARCHAR, symbol VARCHAR, side VARCHAR, intent VARCHAR,
        seq INTEGER, qty DOUBLE, "type" VARCHAR, limit_px DOUBLE,
        status VARCHAR CHECK (status IN
            ('pending','sent','filled','cancelled','rejected','stale')),
        submitted_at TIMESTAMP, filled_at TIMESTAMP, fill_px DOUBLE, fees DOUBLE)""",
    """CREATE TABLE IF NOT EXISTS paper_positions (
        broker VARCHAR NOT NULL, profile_id VARCHAR NOT NULL, symbol VARCHAR NOT NULL,
        qty DOUBLE, avg_px DOUBLE, updated_at TIMESTAMP,
        PRIMARY KEY (broker, profile_id, symbol))""",
    """CREATE TABLE IF NOT EXISTS paper_equity (
        broker VARCHAR NOT NULL, profile_id VARCHAR NOT NULL, "date" DATE NOT NULL,
        equity DOUBLE, backtest_equity DOUBLE, PRIMARY KEY (broker, profile_id, "date"))""",
    """CREATE TABLE IF NOT EXISTS paper_events (
        ts TIMESTAMP NOT NULL, "type" VARCHAR NOT NULL CHECK ("type" IN
            ('fill','kill','mismatch','limit','decay','order_conflict','order_rejected',
             'broker_error','stale_data','info')), detail JSON)""",
    """CREATE TABLE IF NOT EXISTS paper_state (
        broker VARCHAR NOT NULL, profile_id VARCHAR NOT NULL,
        kill_tripped BOOLEAN NOT NULL DEFAULT FALSE, kill_reason VARCHAR, kill_ts TIMESTAMP,
        broker_errors INTEGER DEFAULT 0, reset_by VARCHAR, reset_ts TIMESTAMP,
        PRIMARY KEY (broker, profile_id))""",
]

TABLES = [
    "bars", "instruments", "context_series", "corporate_events", "signals", "ensemble_signals",
    "scans", "jobs", "backtest_runs", "backtest_splits", "backtest_trades", "equity_curves",
    "agent_briefs", "agent_steps", "llm_usage_daily", "llm_eval_runs", "macro_snapshots",
    "news_items", "sentiment_daily", "alerts_log", "user_trades", "pairs", "regime_states",
    "portfolio_plans", "robustness_runs", "stat_checks", "indicator_scorecard", "paper_orders",
    "paper_positions", "paper_equity", "paper_events", "paper_state",
]  # fmt: skip


def naive_utc(ts: datetime | pd.Timestamp) -> datetime:
    """Aware instant -> naive UTC datetime for storage. Naive input is rejected."""
    if ts.tzinfo is None:
        raise ValueError("naive datetime: instants must be timezone-aware")
    t = ts.astimezone(UTC).replace(tzinfo=None)
    return t.to_pydatetime() if isinstance(t, pd.Timestamp) else t


def _col_naive(s: pd.Series) -> pd.Series:
    """Aware column -> naive UTC for storage. A naive column with values is rejected."""
    s = pd.to_datetime(s)
    if s.dt.tz is None:
        if s.notna().any():
            raise ValueError(f"naive timestamps in column {s.name!r}: instants must be UTC-aware")
        return s
    return s.dt.tz_convert("UTC").dt.tz_localize(None)


def _col_aware(s: pd.Series) -> pd.Series:
    """Stored naive-UTC column -> UTC-aware."""
    s = pd.to_datetime(s)
    return s.dt.tz_localize("UTC") if s.dt.tz is None else s.dt.tz_convert("UTC")


def apply_adjustment(df: pd.DataFrame) -> pd.DataFrame:
    """Adjusted OHLC from the factor `adj_close / close` (spec 6.1); rows without adj_close keep 1."""
    out = df.copy()
    factor = (out["adj_close"] / out["close"]).where(out["adj_close"].notna(), 1.0)
    factor = factor.where(out["close"] > 0, 1.0)
    for c in ("open", "high", "low", "close"):
        out[c] = out[c] * factor
    out["adj_factor"] = factor
    return out


class Store:
    """Single-writer DuckDB store."""

    def __init__(self, data_dir: Path | str, *, db_name: str = "tradeos.duckdb") -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / db_name
        self._lock = EngineLock(self.data_dir)
        self._mu = threading.RLock()
        self._con: duckdb.DuckDBPyConnection | None = None

    @classmethod
    def open(cls, data_dir: Path | str, *, port: int | None = None) -> Store:
        """Take the engine lock, open the database, create the schema, recover stale jobs."""
        s = cls(data_dir)
        s._lock.acquire(port=port)  # raises EngineBusy when another process holds it
        try:
            s._con = duckdb.connect(str(s.path))
            s._con.execute("SET TimeZone='UTC'")
            s._init_schema()
            s.recover_jobs()
        except Exception:
            s.close()
            raise
        return s

    def close(self) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None
        self._lock.release()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def con(self) -> duckdb.DuckDBPyConnection:
        if self._con is None:
            raise RuntimeError("store is closed")
        return self._con

    # ---- generic helpers -------------------------------------------------------------
    def execute(self, sql: str, params: Sequence[Any] | None = None) -> None:
        with self._mu:
            self.con.execute(sql, list(params or []))

    def query_df(self, sql: str, params: Sequence[Any] | None = None) -> pd.DataFrame:
        with self._mu:
            return self.con.execute(sql, list(params or [])).df()

    def query_one(self, sql: str, params: Sequence[Any] | None = None) -> tuple[Any, ...] | None:
        with self._mu:
            rows = self.con.execute(sql, list(params or [])).fetchall()  # drains the result
        return rows[0] if rows else None

    def tables(self) -> set[str]:
        rows = self.query_df("SELECT table_name FROM information_schema.tables")
        return set(rows["table_name"])

    # ---- schema ----------------------------------------------------------------------
    def _init_schema(self) -> None:
        with self._mu:
            for stmt in _DDL:
                self.con.execute(stmt)
            self.con.execute(
                "INSERT INTO meta VALUES ('schema_version', ?) ON CONFLICT DO NOTHING",
                [SCHEMA_VERSION],
            )
            self._widen_job_kinds()
            self._widen_paper_events()
        self.set_source_priority(["yahoo", "stooq"])

    def _widen_job_kinds(self) -> None:
        """Week 4 added the job kind `eval`; a store made earlier has the old CHECK on `jobs`."""
        old = self.con.execute(
            "SELECT count(*) FROM duckdb_constraints() WHERE table_name='jobs' "
            "AND constraint_type='CHECK' AND expression NOT LIKE '%''eval''%'"
        ).fetchone()
        if old and old[0]:
            self.con.execute("CREATE TABLE jobs_old AS SELECT * FROM jobs")
            self.con.execute("DROP TABLE jobs")
            self.con.execute(
                _DDL[[i for i, s in enumerate(_DDL) if "TABLE IF NOT EXISTS jobs" in s][0]]
            )
            self.con.execute("INSERT INTO jobs SELECT * FROM jobs_old")
            self.con.execute("DROP TABLE jobs_old")

    def _widen_paper_events(self) -> None:
        """Week 9 added event types (order_rejected, broker_error, stale_data, info)."""
        old = self.con.execute(
            "SELECT count(*) FROM duckdb_constraints() WHERE table_name='paper_events' "
            "AND constraint_type='CHECK' AND expression NOT LIKE '%order_rejected%'"
        ).fetchone()
        if old and old[0]:
            self.con.execute("CREATE TABLE paper_events_old AS SELECT * FROM paper_events")
            self.con.execute("DROP TABLE paper_events")
            self.con.execute(
                _DDL[[i for i, s in enumerate(_DDL) if "TABLE IF NOT EXISTS paper_events" in s][0]]
            )
            self.con.execute("INSERT INTO paper_events SELECT * FROM paper_events_old")
            self.con.execute("DROP TABLE paper_events_old")

    def set_source_priority(self, sources: Iterable[str]) -> None:
        """(Re)create `bars_canonical`: one row per (symbol, timeframe, ts), best source wins."""
        order = [s for s in sources if s]
        for s in order:
            if not _SAFE_SOURCE.match(s):
                raise ValueError(f"unsafe source name {s!r}")
        cases = " ".join(f"WHEN source = '{s}' THEN {i}" for i, s in enumerate(order))
        rank = f"CASE {cases} ELSE {len(order)} END" if order else "0"
        with self._mu:
            self.con.execute(
                f"""CREATE OR REPLACE VIEW bars_canonical AS
                SELECT * EXCLUDE (_rn) FROM (
                  SELECT *, row_number() OVER (
                    PARTITION BY symbol, timeframe, ts ORDER BY {rank}, source) AS _rn
                  FROM bars) WHERE _rn = 1"""
            )

    def recover_jobs(self) -> int:
        """Jobs left `running` by a crashed engine are marked `failed` (spec section 7)."""
        with self._mu:
            n = self.query_one("SELECT count(*) FROM jobs WHERE status = 'running'")
            self.con.execute(
                "UPDATE jobs SET status='failed', error='engine stopped while running', "
                "finished_at=? WHERE status='running'",
                [naive_utc(datetime.now(UTC))],
            )
        return int(n[0]) if n else 0

    # ---- bars ------------------------------------------------------------------------
    def upsert_bars(self, df: pd.DataFrame) -> int:
        """Idempotent upsert keyed (symbol, timeframe, ts, source). Returns rows written."""
        if df.empty:
            return 0
        missing = set(BAR_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"bars frame is missing columns: {sorted(missing)}")
        d = df[BAR_COLUMNS].copy()
        for c in ("ts", "close_ts"):
            d[c] = _col_naive(d[c])
        d["fetched_at"] = _col_naive(d["fetched_at"])
        d = d.drop_duplicates(["symbol", "timeframe", "ts", "source"], keep="last")
        with self._mu:
            self.con.register("_bars_in", d)
            try:
                self.con.execute(
                    f"""INSERT INTO bars ({", ".join(BAR_COLUMNS)})
                    SELECT {", ".join(BAR_COLUMNS)} FROM _bars_in
                    ON CONFLICT (symbol, timeframe, ts, source) DO UPDATE SET
                      close_ts=excluded.close_ts, session=excluded.session,
                      open=excluded.open, high=excluded.high, low=excluded.low,
                      close=excluded.close, adj_close=excluded.adj_close,
                      volume=excluded.volume, volume_kind=excluded.volume_kind,
                      fetched_at=excluded.fetched_at, is_final=excluded.is_final"""
                )
            finally:
                self.con.unregister("_bars_in")
        return len(d)

    def replace_series(self, df: pd.DataFrame, symbol: str, timeframe: str, source: str) -> int:
        """Full refetch after an adjustment change: delete the series and write the new one."""
        with self._mu:
            self.con.execute("BEGIN")
            try:
                self.con.execute(
                    "DELETE FROM bars WHERE symbol=? AND timeframe=? AND source=?",
                    [symbol, timeframe, source],
                )
                n = self.upsert_bars(df)
                self.con.execute("COMMIT")
            except Exception:
                self.con.execute("ROLLBACK")
                raise
        return n

    def max_ts(self, symbol: str, timeframe: str, source: str) -> datetime | None:
        r = self.query_one(
            "SELECT max(ts) FROM bars WHERE symbol=? AND timeframe=? AND source=?",
            [symbol, timeframe, source],
        )
        return r[0].replace(tzinfo=UTC) if r and r[0] is not None else None

    def choose_source(
        self,
        symbol: str,
        timeframe: str,
        start: datetime | None,
        end: datetime | None,
        sources: Sequence[str] | None = None,
    ) -> str | None:
        """One source for the whole window (never spliced): most rows wins, ties by priority."""
        where, params = self._window("symbol=? AND timeframe=?", [symbol, timeframe], start, end)
        counts = self.query_df(
            f"SELECT source, count(*) AS n FROM bars WHERE {where} GROUP BY 1", params
        )
        if counts.empty:
            return None
        have = dict(zip(counts["source"], counts["n"], strict=True))
        # listed sources win; unlisted ones (e.g. an offline `synthetic` fetch) are used only
        # when no listed source has data, so demo bars can never shadow real ones
        cands = [s for s in (sources or []) if s in have] or sorted(have)
        return max(cands, key=lambda s: (have[s], -cands.index(s)))

    @staticmethod
    def _window(
        base: str, params: list[Any], start: datetime | None, end: datetime | None
    ) -> tuple[str, list[Any]]:
        where = base
        if start is not None:
            where += " AND ts >= ?"
            params.append(naive_utc(start))
        if end is not None:
            where += " AND ts <= ?"
            params.append(naive_utc(end))
        return where, params

    def read_bars(
        self,
        symbol: str,
        timeframe: str,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        source: str | None = None,
        sources: Sequence[str] | None = None,
        decision_time: datetime | None = None,
        latency_s: int = 0,
        final_only: bool = False,
        adjusted: bool = False,
    ) -> pd.DataFrame:
        """Bars indexed by UTC `ts`.

        `decision_time` applies the visibility rule `close_ts <= decision_time - latency_s`
        (completed bars only, spec 6.1). `final_only` is what a live scan uses.
        """
        src = source or self.choose_source(symbol, timeframe, start, end, sources)
        if src is None:
            return self._empty_bars()
        where, params = self._window(
            "symbol=? AND timeframe=? AND source=?", [symbol, timeframe, src], start, end
        )
        if decision_time is not None:
            if decision_time.tzinfo is None:
                raise ValueError("naive decision_time")
            where += " AND close_ts <= ?"
            params.append(naive_utc(decision_time - timedelta(seconds=latency_s)))
        if final_only:
            where += " AND is_final"
        df = self.query_df(f"SELECT * FROM bars WHERE {where} ORDER BY ts", params)
        for c in ("ts", "close_ts", "fetched_at"):
            df[c] = _col_aware(df[c])
        df = df.set_index("ts", drop=False)
        df.index.name = "ts"
        df = df.drop(columns=["ts"])
        return apply_adjustment(df) if adjusted else df

    @staticmethod
    def _empty_bars() -> pd.DataFrame:
        idx = pd.DatetimeIndex([], tz="UTC", name="ts")
        cols = [c for c in BAR_COLUMNS if c != "ts"]
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in cols}, index=idx)

    # ---- instruments -----------------------------------------------------------------
    def upsert_instruments(self, items: Iterable[Any]) -> int:
        n = 0
        for i in items:
            d = i.model_dump() if hasattr(i, "model_dump") else dict(i)
            cols = [
                "symbol", "asset_class", "calendar", "tick_size", "pip_size", "contract_size",
                "spread", "swap_long", "swap_short", "financing", "currency",
            ]  # fmt: skip
            sets = ", ".join(f"{c}=excluded.{c}" for c in cols[1:])
            self.execute(
                f"INSERT INTO instruments ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
                f"ON CONFLICT (symbol) DO UPDATE SET {sets}",
                [d.get(c) for c in cols],
            )
            n += 1
        return n

    def get_calendar(self, symbol: str) -> str | None:
        r = self.query_one("SELECT calendar FROM instruments WHERE symbol=?", [symbol])
        return str(r[0]) if r else None

    # ---- scans, signals, jobs --------------------------------------------------------
    def upsert_scan(
        self, scan_id: str, profile_id: str, bar_close_ts: datetime, **fields: Any
    ) -> None:
        """Reuse the row for a repeated trigger: same scan_id, signals are upserted (spec 3.1)."""
        row = {
            "profile_id": profile_id,
            "bar_close_ts": naive_utc(bar_close_ts),
            "status": fields.get("status", "running"),
            "symbols": fields.get("symbols"),
            "code_version": fields.get("code_version"),
            "config_hash": fields.get("config_hash"),
            "bars_hash": fields.get("bars_hash"),
            "started_at": naive_utc(fields.get("started_at") or datetime.now(UTC)),
            "finished_at": naive_utc(fields["finished_at"]) if fields.get("finished_at") else None,
        }
        cols = ["scan_id", *row]
        sets = ", ".join(f"{c}=excluded.{c}" for c in row if c != "started_at")
        self.execute(
            f"INSERT INTO scans ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
            f"ON CONFLICT (scan_id) DO UPDATE SET {sets}",
            [scan_id, *row.values()],
        )

    def upsert_signals(self, scan_id: str, signals: Iterable[Signal]) -> int:
        n = 0
        for s in signals:
            self.execute(
                """INSERT INTO signals (symbol, ts, timeframe, profile_id, strategy_key, family,
                     action, confidence, reason, evidence, horizon_days, legs, scan_id)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT (profile_id, symbol, timeframe, ts, strategy_key, scan_id)
                   DO UPDATE SET action=excluded.action, confidence=excluded.confidence,
                     reason=excluded.reason, evidence=excluded.evidence""",
                [
                    s.symbol, naive_utc(s.ts), s.timeframe, s.profile_id, s.strategy_key, s.family,
                    s.action, s.confidence, s.reason, canonical_json(s.evidence), s.horizon_days,
                    canonical_json([leg.model_dump() for leg in s.legs]) if s.legs else None,
                    scan_id,
                ],
            )  # fmt: skip
            n += 1
        return n

    def upsert_ensemble(self, scan_id: str, signals: Iterable[Any]) -> int:
        """Ensemble rows are keyed (profile, symbol, timeframe, ts, scan_id): reruns replace them."""
        n = 0
        for s in signals:
            self.execute(
                """INSERT INTO ensemble_signals (symbol, ts, timeframe, profile_id, action, score,
                     confidence, regime, weights, sizing, scan_id) VALUES (?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT (profile_id, symbol, timeframe, ts, scan_id) DO UPDATE SET
                     action=excluded.action, score=excluded.score, confidence=excluded.confidence,
                     regime=excluded.regime, weights=excluded.weights, sizing=excluded.sizing""",
                [
                    s.symbol, naive_utc(s.ts), s.timeframe, s.profile_id, s.action, s.score,
                    s.confidence, s.regime, canonical_json(s.weights),
                    canonical_json(s.sizing.model_dump()) if s.sizing else None, scan_id,
                ],
            )  # fmt: skip
            n += 1
        return n

    def previous_ensemble_action(
        self, profile_id: str, symbol: str, before: datetime
    ) -> str | None:
        """Action of the newest ensemble signal strictly before `before` (for change detection)."""
        r = self.query_one(
            "SELECT action FROM ensemble_signals WHERE profile_id=? AND symbol=? AND ts < ? "
            "ORDER BY ts DESC LIMIT 1",
            [profile_id, symbol, naive_utc(before)],
        )
        return str(r[0]) if r else None

    def previous_ensemble(
        self, profile_id: str, symbol: str, before: datetime
    ) -> tuple[str, float] | None:
        """(action, confidence) of the newest ensemble signal strictly before `before`."""
        r = self.query_one(
            "SELECT action, confidence FROM ensemble_signals WHERE profile_id=? AND symbol=? "
            "AND ts < ? ORDER BY ts DESC LIMIT 1",
            [profile_id, symbol, naive_utc(before)],
        )
        return (str(r[0]), float(r[1])) if r else None

    def create_job(self, job_id: str, kind: str, params: dict[str, Any]) -> None:
        self.execute(
            "INSERT INTO jobs (job_id, kind, params, status, progress, created_at) "
            "VALUES (?,?,?,'running',0,?)",
            [job_id, kind, canonical_json(params), naive_utc(datetime.now(UTC))],
        )

    def finish_job(
        self, job_id: str, status: str, result_ref: str | None = None, error: str | None = None
    ) -> None:
        self.execute(
            "UPDATE jobs SET status=?, progress=?, result_ref=?, error=?, finished_at=? WHERE job_id=?",
            [
                status,
                1.0 if status == "done" else None,
                result_ref,
                error,
                naive_utc(datetime.now(UTC)),
                job_id,
            ],
        )

    # ---- backtests -------------------------------------------------------------------
    def get_split(self, profile_id: str, symbol: str, family: str) -> date | None:
        r = self.query_one(
            "SELECT split_date FROM backtest_splits WHERE profile_id=? AND symbol=? AND family=?",
            [profile_id, symbol, family],
        )
        return r[0] if r else None

    def write_split_once(
        self, profile_id: str, symbol: str, family: str, split_date: date, fraction: float
    ) -> date:
        """Store the calendar split date the first time only; later calls return the stored one.

        There is deliberately no update method: the split never moves (spec 6.5, fixed split).
        """
        self.execute(
            "INSERT INTO backtest_splits VALUES (?,?,?,?,?,?) ON CONFLICT DO NOTHING",
            [profile_id, symbol, family, split_date, fraction, naive_utc(datetime.now(UTC))],
        )
        stored = self.get_split(profile_id, symbol, family)
        assert stored is not None
        return stored

    def save_backtest(
        self, run: dict[str, Any], trades: pd.DataFrame, equity: pd.DataFrame
    ) -> None:
        """Persist one run; rerunning the same run_id replaces its rows (deterministic id)."""
        rid = run["run_id"]
        with self._mu:
            self.con.execute("BEGIN")
            try:
                for tbl in ("backtest_trades", "equity_curves", "backtest_runs"):
                    self.con.execute(f"DELETE FROM {tbl} WHERE run_id=?", [rid])
                self.con.execute(
                    """INSERT INTO backtest_runs (run_id, profile_id, symbol, strategy_key,
                         "start", "end", params, costs, metrics, benchmark, n_trades,
                         code_version, config_hash, seed, slice, split_date, created_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    [
                        rid, run["profile_id"], run["symbol"], run["strategy_key"], run["start"],
                        run["end"], canonical_json(run["params"]), canonical_json(run["costs"]),
                        canonical_json(run["metrics"]), canonical_json(run["benchmark"]),
                        run["n_trades"], run["code_version"], run["config_hash"], run["seed"],
                        run["slice"], run.get("split_date"), naive_utc(datetime.now(UTC)),
                    ],
                )  # fmt: skip
                if not trades.empty:
                    t = trades.copy()
                    t.insert(0, "run_id", rid)
                    for c in ("entry_ts", "exit_ts"):
                        t[c] = _col_naive(t[c])
                    self.con.register("_t_in", t)
                    self.con.execute(
                        """INSERT INTO backtest_trades SELECT run_id, entry_ts, exit_ts, side,
                           entry_px, exit_px, qty, fees, slippage, pnl, exit_reason FROM _t_in"""
                    )
                    self.con.unregister("_t_in")
                e = equity.copy()
                e.insert(0, "run_id", rid)
                e["ts"] = _col_naive(e["ts"])
                self.con.register("_e_in", e)
                self.con.execute(
                    """INSERT INTO equity_curves SELECT run_id, ts, equity, benchmark_equity,
                       drawdown FROM _e_in"""
                )
                self.con.unregister("_e_in")
                self.con.execute("COMMIT")
            except Exception:
                self.con.execute("ROLLBACK")
                raise


__all__ = ["BAR_COLUMNS", "TABLES", "EngineBusy", "Store", "apply_adjustment", "naive_utc"]
