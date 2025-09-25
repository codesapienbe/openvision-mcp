"""Statistics collection service for request and inference metrics."""

from __future__ import annotations

import threading
from typing import Optional


class StatsService:
    """Thread-safe statistics collector for simple metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total_requests: int = 0
        self.successful_requests: int = 0
        self.failed_requests: int = 0
        self.inference_times_ms: list[float] = []

    def increment_request(self, success: bool = True) -> None:
        with self._lock:
            self.total_requests += 1
            if success:
                self.successful_requests += 1
            else:
                self.failed_requests += 1

    def record_inference_time(self, ms: float) -> None:
        with self._lock:
            self.inference_times_ms.append(ms)

    def snapshot(self) -> dict:
        with self._lock:
            avg: Optional[float] = None
            if self.inference_times_ms:
                avg = sum(self.inference_times_ms) / len(self.inference_times_ms)

            return {
                "total_requests": self.total_requests,
                "successful_requests": self.successful_requests,
                "failed_requests": self.failed_requests,
                "average_inference_ms": avg,
            }
