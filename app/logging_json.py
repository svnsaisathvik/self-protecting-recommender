"""One JSON object per line on stdout.

These lines are the contract the rest of the system depends on:
Filebeat ships them, Elasticsearch indexes them, Kibana charts them and the
AIOps services (canary gate, watcher, chatops) compute error rate and latency
from them. Every line carries version / commit / track / pod so canary and
stable traffic can be told apart.
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

import config

_STATIC_FIELDS = {
    "version": config.APP_VERSION,
    "commit": config.GIT_COMMIT,
    "track": config.TRACK,
    "pod": config.POD_NAME,
}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc)
        line = {"ts": ts.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ts.microsecond // 1000:03d}Z"}
        fields = record.msg if isinstance(record.msg, dict) else {"event": "log", "message": record.getMessage()}
        line.update(fields)
        line.update(_STATIC_FIELDS)
        if record.levelno >= logging.ERROR:
            line["level"] = record.levelname.lower()
        return json.dumps(line, separators=(",", ":"), default=str)


def get_logger(name: str = "recommender") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_event(event: str, level: int = logging.INFO, **fields) -> None:
    """Write one structured line, e.g. log_event("request", ep="/recommend", status=200)."""
    get_logger().log(level, {"event": event, **fields})
