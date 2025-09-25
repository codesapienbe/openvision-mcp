"""Simple in-memory TTL cache service used for duplicate request caching."""

from __future__ import annotations

import threading
import time
from typing import Any, Optional


class CacheService:
    """Thread-safe in-memory TTL cache.

    This is intentionally simple: keys map to (value, expiry_timestamp).
    """

    def __init__(self, max_size: int = 1024, default_ttl_seconds: int = 60) -> None:
        self._store: dict[str, tuple[Any, float]] = {}
        self._lock = threading.Lock()
        self.max_size = max_size
        self.default_ttl_seconds = default_ttl_seconds

    def get(self, key: str) -> Optional[Any]:
        now = time.time()
        with self._lock:
            record = self._store.get(key)
            if not record:
                return None
            value, expires = record
            if expires < now:
                # expired
                try:
                    del self._store[key]
                except KeyError:
                    pass
                return None
            return value

    def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        expires = time.time() + (
            ttl_seconds if ttl_seconds is not None else self.default_ttl_seconds
        )
        with self._lock:
            if len(self._store) >= self.max_size:
                # simple eviction: remove oldest entry
                oldest_key = min(self._store.keys(), key=lambda k: self._store[k][1])
                try:
                    del self._store[oldest_key]
                except KeyError:
                    pass
            self._store[key] = (value, expires)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
