"""Scan scheduler (spec 3.1, 8.1): each daily profile scans at `close_ts + scan_delay_min`.

`due` is pure (profile, config, now, what already ran), so catch-up after a sleep is just calling
it again: a missed bar is scanned once, a done bar never twice (the scan id is deterministic).
`Scheduler.tick` runs what is due through a callback; `start` polls it on a daemon thread.
Intraday profiles are skipped until their adapters exist (Weeks 6-7).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from yourtradinghelp.core.config import Config
from yourtradinghelp.core.ids import scan_id as make_scan_id
from yourtradinghelp.data.store import Store
from yourtradinghelp.profiles.model import Profile
from yourtradinghelp.scan import scan_instants_between

log = logging.getLogger(__name__)
LOOKBACK_DAYS = 5  # a bar older than this is not caught up


def due(profile: Profile, cfg: Config, now: datetime, store: Store) -> datetime | None:
    """Bar close of the newest bar whose scan instant has passed and which has no finished scan."""
    try:
        # intraday bars are caught up for one day only: a missed 5-minute bar is not replayed later
        back = timedelta(days=LOOKBACK_DAYS if profile.timeframe == "1d" else 1)
        past = scan_instants_between(profile, cfg, now - back, now)
    except NotImplementedError:
        return None
    if not past:
        return None
    close, _ = past[-1]
    r = store.query_one(
        "SELECT status FROM scans WHERE scan_id=?",
        [make_scan_id(profile.id, close.astimezone(UTC))],
    )
    return None if r is not None and r[0] == "done" else close


class Scheduler:
    def __init__(
        self,
        store: Store,
        cfg: Config,
        profiles: dict[str, Profile],
        run: Callable[[Profile, datetime], object],
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.store, self.cfg, self.profiles, self.run, self.clock = store, cfg, profiles, run, clock
        self._started: dict[str, datetime] = {}  # scan id -> bar close, handed to `run` here
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def tick(self, now: datetime | None = None) -> list[tuple[str, datetime]]:
        now = now or self.clock()
        old = now - timedelta(days=LOOKBACK_DAYS + 1)  # `due` never returns these again
        self._started = {k: c for k, c in self._started.items() if c >= old}
        fired: list[tuple[str, datetime]] = []
        for pid in self.cfg.profiles.active:
            prof = self.profiles.get(pid)
            if prof is None:
                continue
            close = due(prof, self.cfg, now, self.store)
            if close is None:
                continue
            sid = make_scan_id(pid, close.astimezone(UTC))
            if sid in self._started:
                continue
            self._started[sid] = close
            try:
                self.run(prof, close)
                fired.append((pid, close))
            except Exception:  # one failing profile must not stop the others; the next tick retries
                log.exception("scheduled scan failed for %s", pid)
                self._started.pop(sid, None)
        return fired

    def start(self, every_s: float = 30.0) -> None:
        def loop() -> None:
            while not self._stop.wait(every_s):
                try:
                    self.tick()
                except Exception:
                    log.exception("scheduler tick failed")

        self._thread = threading.Thread(target=loop, name="yourtradinghelp-scheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
