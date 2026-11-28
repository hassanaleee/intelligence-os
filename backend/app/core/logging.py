"""Structured logging configuration with request/tenant context and credential redaction."""
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import sys
from typing import Optional

from app.core.config import settings
from app.core.redaction import redact_credentials

request_id_ctx: ContextVar[Optional[str]] = ContextVar("request_id", default=None)
org_id_ctx: ContextVar[Optional[str]] = ContextVar("org_id", default=None)
user_id_ctx: ContextVar[Optional[str]] = ContextVar("user_id", default=None)


class ContextRedactionFilter(logging.Filter):
    """Injects correlation IDs and redacts credentials from log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_ctx.get() or "-"
        record.org_id = org_id_ctx.get() or "-"
        record.user_id = user_id_ctx.get() or "-"
        if isinstance(record.msg, str):
            record.msg = redact_credentials(record.msg)
        if record.args:
            try:
                formatted = record.getMessage()
                record.msg = redact_credentials(formatted)
                record.args = None
            except Exception:
                pass
        return True


class JsonLogFormatter(logging.Formatter):
    """Structured JSON log formatter for production observability."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_credentials(record.getMessage()),
            "request_id": getattr(record, "request_id", None) or request_id_ctx.get() or "-",
            "org_id": getattr(record, "org_id", None) or org_id_ctx.get() or "-",
            "user_id": getattr(record, "user_id", None) or user_id_ctx.get() or "-",
        }
        if record.exc_info:
            payload["exception"] = redact_credentials(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def configure_logging() -> None:
    """Configures root logging with structured JSON or text formatting and redaction."""
    level_name = (settings.LOG_LEVEL or ("DEBUG" if settings.DEBUG else "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)
    if settings.DEBUG and level > logging.DEBUG:
        level = logging.DEBUG

    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(ContextRedactionFilter())

    if (settings.LOG_FORMAT or "text").lower() == "json":
        handler.setFormatter(JsonLogFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] [req=%(request_id)s org=%(org_id)s] %(name)s: %(message)s"
            )
        )

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
