"""Simple in-memory request limits, to protect the OpenAI and Google budgets.

Limits are per server process and reset when it restarts.
"""
import os
import threading
import time
from collections import deque

from fastapi import HTTPException, Request


class RateLimiter:
    def __init__(self, per_client_per_minute: int, total_per_day: int, clock=time.monotonic):
        self.per_client = per_client_per_minute
        self.per_day = total_per_day
        self.clock = clock
        self.lock = threading.Lock()
        self.clients: dict[str, deque] = {}
        self.day_start = clock()
        self.day_count = 0

    def check(self, client: str) -> None:
        now = self.clock()
        with self.lock:
            if now - self.day_start >= 86400:
                self.day_start, self.day_count = now, 0
            # Forget clients with no request in the last minute
            for key in [k for k, hits in self.clients.items() if now - hits[-1] >= 60]:
                del self.clients[key]
            hits = self.clients.get(client, deque())
            while hits and now - hits[0] >= 60:
                hits.popleft()
            if len(hits) >= self.per_client:
                raise HTTPException(429, "Too many requests. Please wait a minute and try again.")
            if self.day_count >= self.per_day:
                raise HTTPException(429, "Daily limit reached. Please try again tomorrow.")
            hits.append(now)
            self.clients[client] = hits
            self.day_count += 1


limiter = RateLimiter(
    int(os.getenv("RATE_LIMIT_PER_MINUTE", "10")),
    int(os.getenv("RATE_LIMIT_PER_DAY", "200")),
)


def enforce_rate_limit(request: Request) -> None:
    limiter.check(request.client.host if request.client else "unknown")
