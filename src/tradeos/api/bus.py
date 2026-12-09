"""WebSocket event bus (spec 8.2): JSON events `{type, ts, payload}`, topic subscriptions.

`publish` may be called from any thread (job workers); delivery happens on the event loop.
A slow client drops its oldest events instead of blocking the engine (bounded queue).
"""

from __future__ import annotations

import asyncio
import fnmatch
import threading
from datetime import UTC, datetime
from typing import Any

QUEUE_MAX = 1000


class Subscriber:
    def __init__(self, patterns: list[str] | None = None) -> None:
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(QUEUE_MAX)
        self.patterns = patterns or ["*"]
        self.dropped = 0

    def wants(self, event_type: str) -> bool:
        return any(fnmatch.fnmatchcase(event_type, p) for p in self.patterns)


class EventBus:
    def __init__(self) -> None:
        self._subs: list[Subscriber] = []
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self.history: list[dict[str, Any]] = []  # last events, for tests and late joiners

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self, patterns: list[str] | None = None) -> Subscriber:
        sub = Subscriber(patterns)
        with self._lock:
            self._subs.append(sub)
        return sub

    def unsubscribe(self, sub: Subscriber) -> None:
        with self._lock:
            if sub in self._subs:
                self._subs.remove(sub)

    def publish(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        ev = {
            "type": event_type,
            "ts": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "payload": payload,
        }
        with self._lock:
            subs = [s for s in self._subs if s.wants(event_type)]
            self.history = [*self.history[-199:], ev]
        loop = self._loop
        for s in subs:
            if loop is None:
                self._put(s, ev)
            else:
                loop.call_soon_threadsafe(self._put, s, ev)
        return ev

    @staticmethod
    def _put(sub: Subscriber, ev: dict[str, Any]) -> None:
        if sub.queue.full():
            sub.queue.get_nowait()
            sub.dropped += 1
        sub.queue.put_nowait(ev)
