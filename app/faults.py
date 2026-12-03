"""Fault injection used to create a deliberately bad build for the demo.

Switches live in faults.json (committed to git, so a push creates the bad
build). Environment variables FAULT_ERROR_RATE / FAULT_EXTRA_LATENCY_MS /
FAULT_DELAY_SECONDS override the file for quick local experiments.

Faults only affect /recommend. Health probes stay green on purpose: Kubernetes
thinks the pod is fine, so only the log-based AIOps layer can catch it.
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

_STARTED_AT = time.monotonic()


@dataclass(frozen=True)
class Faults:
    error_rate: float = 0.0       # 0.0 - 1.0, share of requests that fail with 500
    extra_latency_ms: int = 0     # added to every affected request
    delay_seconds: int = 0        # faults stay off until the process is this old

    @property
    def any_enabled(self) -> bool:
        return self.error_rate > 0 or self.extra_latency_ms > 0

    def active(self, now: float | None = None) -> bool:
        uptime = (time.monotonic() if now is None else now) - _STARTED_AT
        return self.any_enabled and uptime >= self.delay_seconds

    def should_fail(self, rng: random.Random = random) -> bool:
        return self.active() and rng.random() < self.error_rate

    def extra_latency_s(self) -> float:
        return self.extra_latency_ms / 1000 if self.active() else 0.0


def load(path: Path) -> Faults:
    data = json.loads(path.read_text()) if path.exists() else {}
    env = {
        "error_rate": os.getenv("FAULT_ERROR_RATE"),
        "extra_latency_ms": os.getenv("FAULT_EXTRA_LATENCY_MS"),
        "delay_seconds": os.getenv("FAULT_DELAY_SECONDS"),
    }
    data.update({k: v for k, v in env.items() if v is not None})
    return Faults(
        error_rate=min(max(float(data.get("error_rate", 0.0)), 0.0), 1.0),
        extra_latency_ms=max(int(float(data.get("extra_latency_ms", 0))), 0),
        delay_seconds=max(int(float(data.get("delay_seconds", 0))), 0),
    )
