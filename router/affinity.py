"""Session pinning (model affinity).

An agent resends its system prompt, tool definitions, files and previous
steps on every turn. Prefix caching makes that repeated input much
cheaper, but the cache belongs to the model that processed it: if turn 3
goes to model A and turn 4 to model B, B must process the whole
conversation again at the full input rate. Switching models mid-session
can also break the agent's parser (different tool-call formatting) and
change how the existing reasoning is interpreted.

So the router should choose a model once per session and keep the rest
of the session on it. The client sends an ``X-Model-Affinity`` header
with an opaque session id; the first request is routed normally and the
result is pinned, every later request with the same id skips routing and
reports ``"pinned": true``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable, Dict, Optional


@dataclass
class Pin:
    affinity_id: str
    model: str
    task: Optional[str]
    created_at: float
    expires_at: float
    hits: int = 0


class AffinityStore:
    """Thread-safe in-memory pin store with TTL.

    ``clock`` returns the current time in seconds (injectable for tests).
    A Redis-backed store would expose the same four methods.
    """

    def __init__(self, ttl_seconds: float = 1800.0, clock: Optional[Callable[[], float]] = None):
        self.ttl_seconds = float(ttl_seconds)
        self._clock = clock or __import__("time").time
        self._pins: Dict[str, Pin] = {}
        self._lock = threading.Lock()

    def get(self, affinity_id: Optional[str]) -> Optional[Pin]:
        if not affinity_id:
            return None
        now = self._clock()
        with self._lock:
            pin = self._pins.get(affinity_id)
            if pin is None:
                return None
            if pin.expires_at <= now:
                del self._pins[affinity_id]
                return None
            pin.hits += 1
            pin.expires_at = now + self.ttl_seconds  # sliding TTL: active sessions stay pinned
            return pin

    def pin(self, affinity_id: str, model: str, task: Optional[str]) -> Pin:
        now = self._clock()
        pin = Pin(affinity_id=affinity_id, model=model, task=task, created_at=now, expires_at=now + self.ttl_seconds)
        with self._lock:
            self._pins[affinity_id] = pin
        return pin

    def release(self, affinity_id: str) -> bool:
        with self._lock:
            return self._pins.pop(affinity_id, None) is not None

    def sweep(self) -> int:
        """Drop expired pins; returns how many were removed."""
        now = self._clock()
        with self._lock:
            expired = [k for k, p in self._pins.items() if p.expires_at <= now]
            for k in expired:
                del self._pins[k]
        return len(expired)

    def __len__(self) -> int:
        with self._lock:
            return len(self._pins)
