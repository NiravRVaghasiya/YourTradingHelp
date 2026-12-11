"""Token, cost and cap accounting (spec 6.8.6 Cost and budget).

Every call goes to `agent_steps`; `llm_usage_daily` feeds the per-provider daily caps and the
monthly cap. Costs are stored in USD and converted with the fixed `budget.usd_rate` for the cap.
Local models cost 0. Brief counters (per day and per profile) live in the `meta` table.
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd

from yourtradinghelp.agents.llm.types import Capabilities
from yourtradinghelp.core.config import LlmBudget
from yourtradinghelp.data.store import Store


def _locked(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def wrap(self: Any, *a: Any, **k: Any) -> Any:
        with self._lock:
            return fn(self, *a, **k)

    return wrap


@dataclass
class StepRecord:
    agent: str
    alias: str = ""
    provider_id: str = ""
    model_requested: str = ""
    model_returned: str = ""
    protocol: str = ""
    structured_mode: str = ""
    fallback_from: str | None = None
    attempts: int = 0
    prompt_version: str = ""
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    cost: float = 0.0
    currency: str = "USD"
    status: str = "ok"  # ok | fallback | template | failed | skipped
    error_class: str | None = None
    output: dict[str, Any] | None = None  # the validated section, for the trace endpoint


def call_cost(caps: Capabilities, input_tokens: int, output_tokens: int, cached: int = 0) -> float:
    """USD: cached input tokens are billed at the normal input price (a safe upper bound)."""
    return (input_tokens * caps.price_in + output_tokens * caps.price_out) / 1_000_000


class UsageTracker:
    def __init__(
        self,
        store: Store | None,
        budget: LlmBudget,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.store, self.budget, self.clock = store, budget, clock
        self._mem_calls: dict[tuple[date, str], int] = {}
        self._mem_briefs: dict[str, int] = {}
        self._mem_cost: dict[tuple[str, str], float] = {}  # (YYYY-MM, provider) -> USD
        self._lock = threading.RLock()  # parallel agents share one DuckDB connection

    def today(self) -> date:
        return self.clock().astimezone(UTC).date()

    @_locked
    def _upsert_daily(
        self, provider_id: str, model: str, calls: int, tin: int, tout: int, cost: float
    ) -> None:
        d = self.today()
        self._mem_calls[(d, provider_id)] = self._mem_calls.get((d, provider_id), 0) + calls
        mk = (d.strftime("%Y-%m"), provider_id)
        self._mem_cost[mk] = self._mem_cost.get(mk, 0.0) + cost
        if self.store is None or not provider_id:
            return
        self.store.execute(
            """INSERT INTO llm_usage_daily ("date", provider_id, model, calls, input_tokens,
                 output_tokens, cost) VALUES (?,?,?,?,?,?,?)
               ON CONFLICT ("date", provider_id, model) DO UPDATE SET
                 calls = llm_usage_daily.calls + excluded.calls,
                 input_tokens = llm_usage_daily.input_tokens + excluded.input_tokens,
                 output_tokens = llm_usage_daily.output_tokens + excluded.output_tokens,
                 cost = llm_usage_daily.cost + excluded.cost""",
            [d, provider_id, model, calls, tin, tout, cost],
        )

    def count_call(self, provider_id: str, model: str, n: int = 1) -> None:
        """One HTTP request was made (it counts against the provider's daily request cap)."""
        self._upsert_daily(provider_id, model, n, 0, 0, 0.0)

    @_locked
    def record(self, brief_id: str, s: StepRecord) -> None:
        """Log a finished agent step and add its tokens and cost to the daily usage."""
        self._upsert_daily(
            s.provider_id, s.model_returned or s.model_requested, 0,
            s.input_tokens, s.output_tokens, s.cost,
        )  # fmt: skip
        if self.store is None:
            return
        self.store.execute(
            """INSERT INTO agent_steps (brief_id, agent, alias, provider_id, model_requested,
                 model_returned, protocol, structured_mode, fallback_from, attempts, prompt_version,
                 input_tokens, cached_tokens, output_tokens, latency_ms, cost, currency, status,
                 error_class) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [brief_id, s.agent, s.alias, s.provider_id, s.model_requested, s.model_returned,
             s.protocol, s.structured_mode, s.fallback_from, s.attempts, s.prompt_version,
             s.input_tokens, s.cached_tokens, s.output_tokens, s.latency_ms, s.cost, s.currency,
             s.status, s.error_class],
        )  # fmt: skip

    # ---- caps ---------------------------------------------------------------------------
    @_locked
    def calls_today(self, provider_id: str) -> int:
        if self.store is None:
            return self._mem_calls.get((self.today(), provider_id), 0)
        r = self.store.query_one(
            'SELECT coalesce(sum(calls),0) FROM llm_usage_daily WHERE "date"=? AND provider_id=?',
            [self.today(), provider_id],
        )
        return int(r[0]) if r else 0

    @_locked
    def spend_month_usd(self) -> float:
        d = self.today()
        if self.store is None:
            m = d.strftime("%Y-%m")
            return sum(v for (mm, _), v in self._mem_cost.items() if mm == m)
        first = date(d.year, d.month, 1)
        r = self.store.query_one(
            'SELECT coalesce(sum(cost),0) FROM llm_usage_daily WHERE "date">=?', [first]
        )
        return float(r[0]) if r else 0.0

    def monthly_capped(self) -> bool:
        return bool(self.spend_month_usd() * self.budget.usd_rate >= self.budget.monthly_cap)

    # ---- brief counters -------------------------------------------------------------------
    @_locked
    def briefs_today(self, profile_id: str | None = None) -> int:
        if self.store is None:
            return self._mem_briefs.get(self._bkey(profile_id), 0)
        like = f"briefs:{self.today()}:" + (profile_id if profile_id else "%")
        r = self.store.query_one(
            "SELECT coalesce(sum(CAST(value AS INTEGER)),0) FROM meta WHERE key LIKE ?", [like]
        )
        return int(r[0]) if r else 0

    def _bkey(self, profile_id: str | None) -> str:
        return f"{self.today()}:{profile_id or '*'}"

    @_locked
    def count_brief(self, profile_id: str) -> None:
        if self.store is None:
            for k in (self._bkey(profile_id), self._bkey(None)):
                self._mem_briefs[k] = self._mem_briefs.get(k, 0) + 1
            return
        key = f"briefs:{self.today()}:{profile_id}"
        n = self.briefs_today(profile_id) + 1
        self.store.execute(
            "INSERT INTO meta (key, value) VALUES (?,?) ON CONFLICT (key) DO UPDATE SET value=excluded.value",
            [key, str(n)],
        )

    # ---- reports ----------------------------------------------------------------------------
    def report(self, start: date, end: date) -> pd.DataFrame:
        if self.store is None:
            return pd.DataFrame()
        return self.store.query_df(
            'SELECT "date", provider_id, model, calls, input_tokens, output_tokens, cost '
            'FROM llm_usage_daily WHERE "date" BETWEEN ? AND ? ORDER BY "date", provider_id, model',
            [start, end],
        )

    def by_agent(self, start: date, end: date) -> pd.DataFrame:
        if self.store is None:
            return pd.DataFrame()
        return self.store.query_df(
            """SELECT s.agent, count(*) AS steps, sum(s.input_tokens) AS input_tokens,
                      sum(s.output_tokens) AS output_tokens, sum(s.cost) AS cost
               FROM agent_steps s JOIN agent_briefs b USING (brief_id)
               WHERE CAST(b.ts AS DATE) BETWEEN ? AND ? GROUP BY s.agent ORDER BY s.agent""",
            [start, end],
        )
