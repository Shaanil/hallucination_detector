"""Dependency-free metrics and JSON logging helpers."""

from __future__ import annotations

import json
import logging
import time
from collections import Counter


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(
            {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
                "level": record.levelname,
                "message": record.getMessage(),
                "logger": record.name,
            },
            separators=(",", ":"),
        )


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)


class Metrics:
    def __init__(self) -> None:
        self.requests = Counter()
        self.latency_seconds = 0.0

    def observe(self, status: str, latency_seconds: float) -> None:
        self.requests[status] += 1
        self.latency_seconds += latency_seconds

    def prometheus(self) -> str:
        total = sum(self.requests.values())
        lines = [
            "# HELP hallucination_verify_requests_total Verification requests by result.",
            "# TYPE hallucination_verify_requests_total counter",
        ]
        for status, count in sorted(self.requests.items()):
            lines.append(f'hallucination_verify_requests_total{{status="{status}"}} {count}')
        lines.extend(
            [
                "# HELP hallucination_verify_latency_seconds_total Total verification latency.",
                "# TYPE hallucination_verify_latency_seconds_total counter",
                f"hallucination_verify_latency_seconds_total {self.latency_seconds}",
                "# HELP hallucination_verify_requests_seen Current process request count.",
                "# TYPE hallucination_verify_requests_seen gauge",
                f"hallucination_verify_requests_seen {total}",
            ]
        )
        return "\n".join(lines) + "\n"
