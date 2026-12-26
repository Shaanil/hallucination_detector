"""Free, in-process API authentication and rate limiting."""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from secrets import compare_digest


class RateLimitExceeded(Exception):
    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__("rate limit exceeded")
        self.retry_after_seconds = retry_after_seconds


class SlidingWindowRateLimiter:
    """Simple per-client limiter for one-process deployments."""

    def __init__(self, limit: int = 60, window_seconds: int = 60, clock=time.monotonic) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self.clock = clock
        self._requests: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client_id: str) -> None:
        now = self.clock()
        requests = self._requests[client_id]
        while requests and requests[0] <= now - self.window_seconds:
            requests.popleft()
        if len(requests) >= self.limit:
            retry_after = max(1, int(self.window_seconds - (now - requests[0])))
            raise RateLimitExceeded(retry_after)
        requests.append(now)


def configured_api_key() -> str:
    return os.getenv("HALLUCINATION_API_KEY", "")


def is_authorized(provided_key: str | None) -> bool:
    expected_key = configured_api_key()
    if not expected_key:
        return True
    return bool(provided_key) and compare_digest(provided_key, expected_key)
