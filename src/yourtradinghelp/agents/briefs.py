"""Persist and read briefs: `agent_briefs`, `agent_steps`, `macro_snapshots` (spec section 7)."""

from __future__ import annotations

import json
from typing import Any

from yourtradinghelp.agents.graph import BriefResult
from yourtradinghelp.agents.llm.usage import UsageTracker
from yourtradinghelp.core.ids import canonical_json
from yourtradinghelp.data.store import Store, naive_utc


def save_brief(store: Store, usage: UsageTracker, r: BriefResult) -> None:
    """Replace the rows of this brief (a rerun of the same scan and symbol reuses its id)."""
    store.execute("DELETE FROM agent_steps WHERE brief_id=?", [r.brief_id])
    for s in r.steps:
        usage.record(r.brief_id, s)
    payload = {
        "brief": r.brief.model_dump(), "trace": r.trace, "ungrounded": r.ungrounded,
        "steps": [
            {k: v for k, v in s.__dict__.items() if k != "output"} | {"output": s.output} for s in r.steps
        ],
    }  # fmt: skip
    store.execute(
        """INSERT INTO agent_briefs (brief_id, symbol, ts, profile_id, scan_id, provider, prompt_versions,
             brief, agents_called, missing_agents, grounded, critic_verdict, evidence_quality, budget_limited)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT (brief_id) DO UPDATE SET provider=excluded.provider,
             prompt_versions=excluded.prompt_versions, brief=excluded.brief,
             agents_called=excluded.agents_called, missing_agents=excluded.missing_agents,
             grounded=excluded.grounded, critic_verdict=excluded.critic_verdict,
             evidence_quality=excluded.evidence_quality, budget_limited=excluded.budget_limited""",
        [r.brief_id, r.symbol, naive_utc(r.ts), r.profile_id, r.scan_id, r.provider,
         canonical_json(r.prompt_versions), canonical_json(payload), ",".join(r.agents_called),
         ",".join(r.missing_agents), r.grounded, r.critic_verdict, r.evidence_quality, r.budget_limited],
    )  # fmt: skip


def save_macro(
    store: Store, profile_id: str, scan_id: str, ts: Any, backdrop: dict[str, Any]
) -> None:
    store.execute(
        """INSERT INTO macro_snapshots (profile_id, scan_id, ts, backdrop) VALUES (?,?,?,?)
           ON CONFLICT (profile_id, scan_id) DO UPDATE SET ts=excluded.ts, backdrop=excluded.backdrop""",
        [profile_id, scan_id, naive_utc(ts), canonical_json(backdrop)],
    )


def load_macro(store: Store, profile_id: str, scan_id: str | None = None) -> dict[str, Any] | None:
    sql = "SELECT scan_id, ts, backdrop FROM macro_snapshots WHERE profile_id=?"
    args: list[Any] = [profile_id]
    if scan_id:
        sql += " AND scan_id=?"
        args.append(scan_id)
    r = store.query_one(sql + " ORDER BY ts DESC LIMIT 1", args)
    return None if r is None else {"scan_id": r[0], "ts": str(r[1]), "backdrop": json.loads(r[2])}


def row_to_json(r: Any) -> dict[str, Any]:
    p = json.loads(r["brief"])
    return {
        "brief_id": r["brief_id"], "symbol": r["symbol"], "ts": str(r["ts"]), "profile_id": r["profile_id"],
        "scan_id": r["scan_id"], "provider": r["provider"], "agents_called": str(r["agents_called"]).split(","),
        "missing_agents": [m for m in str(r["missing_agents"] or "").split(",") if m],
        "grounded": bool(r["grounded"]), "critic_verdict": r["critic_verdict"],
        "evidence_quality": r["evidence_quality"], "budget_limited": bool(r["budget_limited"]),
        "prompt_versions": json.loads(r["prompt_versions"]), "brief": p["brief"],
    }  # fmt: skip


def get_brief(store: Store, brief_id: str) -> dict[str, Any] | None:
    df = store.query_df("SELECT * FROM agent_briefs WHERE brief_id=?", [brief_id])
    return None if df.empty else row_to_json(df.iloc[0])


def latest_brief(store: Store, symbol: str, profile_id: str | None = None) -> dict[str, Any] | None:
    sql, args = "SELECT * FROM agent_briefs WHERE symbol=?", [symbol]
    if profile_id:
        sql += " AND profile_id=?"
        args.append(profile_id)
    df = store.query_df(sql + " ORDER BY ts DESC LIMIT 1", args)
    return None if df.empty else row_to_json(df.iloc[0])


def brief_trace(store: Store, brief_id: str) -> dict[str, Any] | None:
    df = store.query_df(
        "SELECT brief, agents_called FROM agent_briefs WHERE brief_id=?", [brief_id]
    )
    if df.empty:
        return None
    p = json.loads(df.iloc[0]["brief"])
    return {
        "brief_id": brief_id,
        "steps": p["steps"],
        "outputs": p["trace"],
        "ungrounded": p["ungrounded"],
    }
