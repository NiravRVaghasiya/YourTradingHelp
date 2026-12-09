"""Response models shared by the route modules (so the OpenAPI schema has one `JobRef`)."""

from __future__ import annotations

from pydantic import BaseModel


class JobRef(BaseModel):
    job_id: str
    scan_id: str | None = None
    note: str | None = None
