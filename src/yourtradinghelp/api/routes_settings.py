"""Week 4 write routes for the Settings app (spec 8.2, 8.3).

`PUT /settings`, `PUT /secrets/{name}`, `POST` and `DELETE /llm/providers`, `PUT /llm/routing`,
`POST /llm/eval`, `GET /llm/eval` and `GET /llm/eval/{run_id}` (the model leaderboard).

Every write validates before it touches a file. Secret values are never returned, logged or
written to YAML.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from yourtradinghelp.agents.factory import make_router
from yourtradinghelp.agents.schemas import AGENT_NAMES
from yourtradinghelp.api.config_io import (
    SECRET_NAMES,
    deep_merge,
    load_raw,
    secret_name_ok,
    secret_value_problem,
    set_dotenv_value,
    write_config,
)
from yourtradinghelp.api.jobs import JobContext
from yourtradinghelp.api.models import JobRef
from yourtradinghelp.core.config import Config, ConfigError, parse_config
from yourtradinghelp.secrets_store import KeychainUnavailable, KeyringStore

_PROVIDER_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")
_CHAIN_REF = re.compile(r"[^/\s]+/\S+")


class ProviderIn(BaseModel):
    preset: str
    id: str | None = None
    base_url: str | None = None
    key_env: str | None = None
    api_version: str | None = None
    deployment: str | None = None


class RoutingIn(BaseModel):
    """Any subset of the routing keys; a key that is present replaces the stored value."""

    local_only: bool | None = None
    allowed_providers: list[str] | None = None
    aliases: dict[str, list[str]] | None = None
    agents: dict[str, str] | None = None
    limits: dict[str, dict[str, float]] | None = None
    budget: dict[str, Any] | None = None
    router: str | None = None
    max_briefs_per_scan: int | None = Field(None, ge=0)
    max_briefs_per_day: int | None = Field(None, ge=0)


class SecretIn(BaseModel):
    value: str


class EvalIn(BaseModel):
    models: list[str] = Field(default=["fake"], min_length=1, max_length=8)


def register(app: FastAPI, p: str, auth: Callable[..., Any]) -> None:
    E = Depends(auth)

    def apply(eng: Any, raw: dict[str, Any]) -> Config:
        """Validate (YAML schema, then the provider registry), write, then swap the live config."""
        try:
            cfg = parse_config(raw)  # schema and the no-literal-secret rule
            make_router(cfg, eng.config_dir, None, env=os.environ if eng.env is None else eng.env)
            cfg = write_config(eng.config_path, raw)
        except ConfigError as e:
            raise HTTPException(422, str(e)) from e
        eng.cfg = cfg
        eng._llm = None  # rebuilt on next use from the new config
        eng._dispatcher = None
        return cfg

    @app.put(f"{p}/settings", tags=["config"])
    def put_settings(patch: dict[str, Any], eng: Any = E) -> dict[str, Any]:
        raw = deep_merge(load_raw(eng.config_path), patch)
        return apply(eng, raw).model_dump(mode="json")

    @app.put(f"{p}/secrets/{{name}}", tags=["config"])
    def put_secret(name: str, body: SecretIn, eng: Any = E) -> dict[str, Any]:
        mode = eng.mode
        if mode == "hosted":
            raise HTTPException(405, "hosted mode reads keys from the server environment")
        if not secret_name_ok(name, SECRET_NAMES):
            raise HTTPException(400, "unknown secret name")
        problem = secret_value_problem(body.value)
        if problem:
            raise HTTPException(400, problem)
        if mode == "desktop":  # the OS keychain, never a file (spec 8.4)
            try:
                (eng.keychain or KeyringStore()).set(name, body.value)
            except KeychainUnavailable as e:
                raise HTTPException(501, f"no OS keychain available: {e}") from e
        else:
            set_dotenv_value(eng.config_dir.parent / ".env", name, body.value)
        (os.environ if eng.env is None else eng.env)[name] = body.value
        eng._llm = None  # providers read their key when built
        eng._dispatcher = None
        return {"name": name, "set": True}

    @app.post(f"{p}/llm/providers", status_code=201, tags=["llm"])
    def add_provider(body: ProviderIn, eng: Any = E) -> dict[str, Any]:
        if body.preset not in eng.llm.reg.presets:
            raise HTTPException(422, f"unknown preset {body.preset!r}")
        pid = body.id or body.preset
        if not _PROVIDER_ID.fullmatch(pid):
            raise HTTPException(422, "id must be 1-40 characters of a-z, 0-9, _ or -")
        if pid in eng.llm.reg.providers:
            raise HTTPException(409, f"provider {pid!r} already exists")
        raw = load_raw(eng.config_path)
        entry = {"id": pid, **body.model_dump(exclude={"id"}, exclude_none=True)}
        raw.setdefault("llm", {}).setdefault("providers", []).append(entry)
        apply(eng, raw)
        v = eng.llm.reg.providers[pid]
        return {"id": v.id, "preset": v.preset, "protocol": v.protocol, "status": v.status, "key_name": v.key_env}  # fmt: skip

    @app.delete(f"{p}/llm/providers/{{provider_id}}", tags=["llm"])
    def remove_provider(provider_id: str, eng: Any = E) -> dict[str, Any]:
        if provider_id == "demo":
            raise HTTPException(409, "the built-in demo provider cannot be removed")
        raw = load_raw(eng.config_path)
        llm = raw.get("llm") or {}
        provs = llm.get("providers") or []
        if not any(x.get("id") == provider_id for x in provs):
            raise HTTPException(404, "unknown provider")
        used = sorted(
            a
            for a, chain in (llm.get("aliases") or {}).items()
            if any(str(r).split("/", 1)[0] == provider_id for r in chain)
        )
        if used:
            raise HTTPException(409, f"provider is used by routing aliases: {used}")
        llm["providers"] = [x for x in provs if x.get("id") != provider_id]
        if provider_id in (llm.get("allowed_providers") or []):
            llm["allowed_providers"] = [x for x in llm["allowed_providers"] if x != provider_id]
        raw["llm"] = llm
        apply(eng, raw)
        return {"id": provider_id, "removed": True}

    @app.put(f"{p}/llm/routing", tags=["llm"])
    def put_routing(body: RoutingIn, eng: Any = E) -> dict[str, Any]:
        patch = body.model_dump(exclude_none=True)
        for alias, chain in patch.get("aliases", {}).items():
            bad = [r for r in chain if not _CHAIN_REF.fullmatch(r)]
            if bad:
                raise HTTPException(422, f"alias {alias!r}: entries must be provider/model: {bad}")
        known_aliases = set(patch.get("aliases", eng.cfg.llm.aliases)) | {
            "fast", "strong", "judge",
        }  # fmt: skip
        for agent, target in patch.get("agents", {}).items():
            if agent not in AGENT_NAMES:
                raise HTTPException(422, f"unknown agent {agent!r}")
            if "/" not in target and target not in known_aliases:
                raise HTTPException(422, f"agent {agent!r}: unknown alias {target!r}")
        raw = load_raw(eng.config_path)
        llm = raw.setdefault("llm", {})
        for k, v in patch.items():
            llm[k] = deep_merge(llm.get(k) or {}, v) if k == "budget" else v
        apply(eng, raw)
        return {"saved": sorted(patch), "resolved": eng.llm.route_table(
            [a for a in AGENT_NAMES if a in eng.cfg.llm.enabled_agents and a != "orchestrator"]
        )}  # fmt: skip

    @app.post(f"{p}/llm/eval", status_code=202, response_model=JobRef, tags=["llm"])
    def start_eval(body: EvalIn, eng: Any = E) -> JobRef:
        for m in body.models:
            if m not in ("fake", "presets") and (
                "/" not in m or m.split("/", 1)[0] not in eng.llm.reg.providers
            ):
                raise HTTPException(
                    422, f"{m!r}: use `fake`, `presets` or a configured provider/model"
                )
        started = datetime.now(UTC).replace(tzinfo=None)

        def job(ctx: JobContext) -> str:
            from yourtradinghelp.evals.run import run_matrix

            ctx.progress(0.05, "running the eval suites")
            run_matrix(eng.cfg, eng.config_dir, eng.store, body.models)
            ctx.progress(0.95, "saving results")
            df = eng.store.query_df(
                "SELECT run_id FROM llm_eval_runs WHERE created_at >= ? ORDER BY created_at",
                [started],
            )
            return ",".join(df["run_id"])

        jid = eng.runner.submit("eval", {"models": body.models}, job)
        return JobRef(job_id=jid, note="run ids arrive in the finished job's result_ref")

    def _eval_row(r: Any) -> dict[str, Any]:
        m = json.loads(r["metrics"])
        return {
            "run_id": r["run_id"], "model": r["model"], "judge_model": r["judge_model"],
            "cost": float(r["cost"]), "created_at": str(r["created_at"]),
            "targets_met": m.get("targets_met", {}), "all_targets_met": all(m.get("targets_met", {}).values()),
            "metrics": {k: v for k, v in m.items() if isinstance(v, int | float) and not isinstance(v, bool)},
        }  # fmt: skip

    @app.get(f"{p}/llm/eval", tags=["llm"])
    def eval_leaderboard(eng: Any = E) -> dict[str, Any]:
        df = eng.store.query_df("SELECT * FROM llm_eval_runs ORDER BY created_at DESC LIMIT 200")
        return {"rows": [_eval_row(r) for _, r in df.iterrows()]}

    @app.get(f"{p}/llm/eval/{{run_id}}", tags=["llm"])
    def eval_run(run_id: str, eng: Any = E) -> dict[str, Any]:
        df = eng.store.query_df("SELECT * FROM llm_eval_runs WHERE run_id=?", [run_id])
        if df.empty:
            raise HTTPException(404, "unknown eval run")
        r = df.iloc[0]
        return {
            **_eval_row(r),
            "full": json.loads(r["metrics"]),
            "prompt_versions": json.loads(r["prompt_versions"]),
        }
