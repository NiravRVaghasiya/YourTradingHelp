"""Job runner (spec 8.2 Jobs): scans and backtests run in the engine, results are written back
by the engine, which is the only DuckDB writer. Every job has an id, can be polled or cancelled
and pushes progress over the event bus.

shortcut: jobs run on a thread pool inside the engine process. The spec's process pool for
CPU-heavy work needs an Arrow / Parquet hand-off (workers may not open the database); move
LightGBM and the scorecard there when profiling shows the GIL is the bottleneck.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from yourtradinghelp.api.bus import EventBus
from yourtradinghelp.data.store import Store

JobFn = Callable[["JobContext"], str | None]


class Cancelled(Exception):
    """Raised inside a job when it was cancelled."""


class JobContext:
    def __init__(self, job_id: str, runner: JobRunner) -> None:
        self.job_id = job_id
        self._runner = runner
        self.cancel_event = threading.Event()

    def progress(self, frac: float, stage: str) -> None:
        if self.cancel_event.is_set():
            raise Cancelled()
        self._runner.store.execute(
            "UPDATE jobs SET progress=? WHERE job_id=?", [float(frac), self.job_id]
        )
        self._runner.bus.publish(
            "job.progress", {"job_id": self.job_id, "stage": stage, "percent": round(100 * frac, 1)}
        )


class JobRunner:
    def __init__(self, store: Store, bus: EventBus, workers: int = 2) -> None:
        self.store, self.bus = store, bus
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="job")
        self._ctx: dict[str, JobContext] = {}
        self._lock = threading.Lock()

    def submit(self, kind: str, params: dict[str, Any], fn: JobFn) -> str:
        job_id = uuid.uuid4().hex[:16]
        self.store.create_job(job_id, kind, params)
        ctx = JobContext(job_id, self)
        with self._lock:
            self._ctx[job_id] = ctx
        self._pool.submit(self._run, ctx, fn)
        return job_id

    def _run(self, ctx: JobContext, fn: JobFn) -> None:
        try:
            ref = fn(ctx)
            self.store.finish_job(ctx.job_id, "done", result_ref=ref)
            self.bus.publish("job.done", {"job_id": ctx.job_id, "result_ref": ref})
        except Cancelled:
            self.store.finish_job(ctx.job_id, "cancelled")
            self.bus.publish("job.failed", {"job_id": ctx.job_id, "error": "cancelled"})
        except Exception as e:  # a job must never take the engine down
            self.store.finish_job(ctx.job_id, "failed", error=f"{type(e).__name__}: {e}")
            self.bus.publish(
                "job.failed", {"job_id": ctx.job_id, "error": f"{type(e).__name__}: {e}"}
            )
        finally:
            with self._lock:
                self._ctx.pop(ctx.job_id, None)

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            ctx = self._ctx.get(job_id)
        if ctx is None:
            return False
        ctx.cancel_event.set()
        return True

    def get(self, job_id: str) -> dict[str, Any] | None:
        df = self.store.query_df("SELECT * FROM jobs WHERE job_id=?", [job_id])
        if df.empty:
            return None
        r = df.iloc[0]
        return {
            "job_id": r["job_id"], "kind": r["kind"], "status": r["status"],
            "progress": None if r["progress"] != r["progress"] else float(r["progress"]),
            "result_ref": None if r["result_ref"] is None or r["result_ref"] != r["result_ref"] else r["result_ref"],
            "error": None if r["error"] is None or r["error"] != r["error"] else r["error"],
            "created_at": str(r["created_at"]), "finished_at": None if r["finished_at"] is None or str(r["finished_at"]) == "NaT" else str(r["finished_at"]),
        }  # fmt: skip

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
