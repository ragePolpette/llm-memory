"""Process-wide logging configuration.

Everything goes to stderr: stdout is reserved for the MCP JSON-RPC stream over stdio.

MEMORY_LOG_FORMAT selects the format:
    console (default)  human-readable lines
    json               one JSON object per line, for log collectors and dashboards

Both structlog events and standard-library loggers (store, indexer, retrieval) use it.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone

import structlog

_HANDLER_NAME = "llm-memory-stderr"


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": "log",
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: int = logging.INFO, fmt: str | None = None) -> None:
    """Route structlog and the standard library loggers to stderr in one format."""

    fmt = (fmt or os.environ.get("MEMORY_LOG_FORMAT") or "console").strip().lower()
    renderer = (structlog.processors.JSONRenderer(ensure_ascii=False) if fmt == "json"
                else structlog.dev.ConsoleRenderer(colors=False))
    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.add_log_level,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=False,
    )

    # The v2 modules log through `logging.getLogger(__name__)`; without a handler their
    # warnings would reach stderr bare and their info messages not at all.
    logger = logging.getLogger("src")
    logger.setLevel(level)
    for handler in list(logger.handlers):
        if handler.get_name() == _HANDLER_NAME:
            logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(_JsonFormatter() if fmt == "json"
                         else logging.Formatter("%(asctime)s [%(levelname)-8s] %(name)s: %(message)s"))
    logger.addHandler(handler)
