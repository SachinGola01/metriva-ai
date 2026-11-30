"""Centralized, secret-safe structured logging for MetrivaAI."""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any, TextIO

from metriva.core.constants import (
    DEFAULT_LOGGER_NAME,
    REDACTED_PLACEHOLDER,
    SENSITIVE_KEY_FRAGMENTS,
)
from metriva.core.enums import LogFormat, LogLevel

_MANAGED_HANDLER_ATTR = "_metriva_managed_handler"
_STANDARD_LOG_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)

_BEARER_PATTERN = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9\-._~+/]+=*")
_KEY_VALUE_SECRET_PATTERN = re.compile(
    r"(?i)\b("
    + "|".join(re.escape(fragment) for fragment in SENSITIVE_KEY_FRAGMENTS)
    + r")\b(\s*[:=]\s*)(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)


def _is_sensitive_key(key: str) -> bool:
    """Return True if a field key appears to hold sensitive credentials."""
    lowered = key.strip().lower()
    return any(fragment in lowered for fragment in SENSITIVE_KEY_FRAGMENTS)


def redact_sensitive_text(text: str) -> str:
    """Mask inline credential values and bearer tokens in log strings."""
    redacted = _BEARER_PATTERN.sub(rf"\1 {REDACTED_PLACEHOLDER}", text)
    return _KEY_VALUE_SECRET_PATTERN.sub(rf"\1\2{REDACTED_PLACEHOLDER}", redacted)


def redact_sensitive_data(value: Any) -> Any:
    """Recursively redact sensitive keys and credential patterns from values."""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if _is_sensitive_key(key_str):
                sanitized[key_str] = REDACTED_PLACEHOLDER
            else:
                sanitized[key_str] = redact_sensitive_data(item)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [redact_sensitive_data(item) for item in value]
    if isinstance(value, str):
        return redact_sensitive_text(value)
    return value


class SensitiveDataFilter(logging.Filter):
    """Logging filter that redacts sensitive fields and credential strings."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_sensitive_text(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = redact_sensitive_data(record.args)
            elif isinstance(record.args, tuple):
                record.args = tuple(redact_sensitive_data(arg) for arg in record.args)

        for key in list(record.__dict__.keys()):
            if key in _STANDARD_LOG_RECORD_ATTRS:
                continue
            if _is_sensitive_key(key):
                record.__dict__[key] = REDACTED_PLACEHOLDER
            else:
                record.__dict__[key] = redact_sensitive_data(record.__dict__[key])
        return True


class StructuredJsonFormatter(logging.Formatter):
    """JSON formatter emitting single-line structured log records."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat()
        payload: dict[str, Any] = {
            "timestamp": timestamp,
            "level": record.levelname,
            "logger": record.name,
            "message": redact_sensitive_text(record.getMessage()),
        }

        extra_context: dict[str, Any] = {}
        for key, value in record.__dict__.items():
            if key in _STANDARD_LOG_RECORD_ATTRS or key.startswith("_"):
                continue
            extra_context[key] = (
                REDACTED_PLACEHOLDER if _is_sensitive_key(key) else redact_sensitive_data(value)
            )
        if extra_context:
            payload["context"] = extra_context

        if record.exc_info:
            payload["exception"] = redact_sensitive_text(self.formatException(record.exc_info))

        return json.dumps(payload, default=str, ensure_ascii=False)


class HumanReadableFormatter(logging.Formatter):
    """Human-readable development formatter with UTC ISO-8601 timestamps."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        message = redact_sensitive_text(record.getMessage())
        base = f"{timestamp} | {record.levelname:<8} | {record.name} | {message}"

        extra_items: list[str] = []
        for key, value in record.__dict__.items():
            if key in _STANDARD_LOG_RECORD_ATTRS or key.startswith("_"):
                continue
            safe_val = (
                REDACTED_PLACEHOLDER if _is_sensitive_key(key) else redact_sensitive_data(value)
            )
            extra_items.append(f"{key}={safe_val}")

        if extra_items:
            base = f"{base} | {' '.join(extra_items)}"

        if record.exc_info:
            exc_text = redact_sensitive_text(self.formatException(record.exc_info))
            base = f"{base}\n{exc_text}"

        return base


def _resolve_log_level(level: LogLevel | str | int) -> int:
    """Resolve a LogLevel enum, string name, or numeric level into a logging level."""
    if isinstance(level, int):
        return level
    raw = level.value if isinstance(level, LogLevel) else str(level).strip().upper()
    mapping = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "WARN": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }
    if raw not in mapping:
        raise ValueError(f"Unsupported log level: {level!r}")
    return mapping[raw]


def _resolve_log_format(log_format: LogFormat | str) -> LogFormat:
    """Resolve a LogFormat enum or string into LogFormat."""
    if isinstance(log_format, LogFormat):
        return log_format
    normalized = str(log_format).strip().lower()
    return LogFormat(normalized)


def normalize_logger_name(name: str | None = None) -> str:
    """Return a consistent logger name within the `metriva` namespace."""
    if name is None or not name.strip():
        return DEFAULT_LOGGER_NAME
    cleaned = name.strip()
    if cleaned == DEFAULT_LOGGER_NAME or cleaned.startswith(f"{DEFAULT_LOGGER_NAME}."):
        return cleaned
    return f"{DEFAULT_LOGGER_NAME}.{cleaned}"


def get_logger(name: str | None = None) -> logging.Logger:
    """Get a logger in the `metriva` namespace without altering root logging."""
    return logging.getLogger(normalize_logger_name(name))


def configure_logging(
    *,
    level: LogLevel | str | int = LogLevel.INFO,
    log_format: LogFormat | str = LogFormat.STRUCTURED,
    logger_name: str = DEFAULT_LOGGER_NAME,
    stream: TextIO | None = None,
    redact_sensitive: bool = True,
) -> logging.Logger:
    """Configure the MetrivaAI package logger cleanly without touching the root logger.

    Calling this function multiple times replaces previously attached MetrivaAI-managed
    handlers so duplicate log records are never emitted.
    """
    resolved_name = normalize_logger_name(logger_name)
    resolved_level = _resolve_log_level(level)
    resolved_format = _resolve_log_format(log_format)

    logger = logging.getLogger(resolved_name)
    logger.setLevel(resolved_level)
    logger.propagate = False

    # Remove previously managed handlers to keep initialization idempotent.
    for existing in list(logger.handlers):
        if getattr(existing, _MANAGED_HANDLER_ATTR, False):
            logger.removeHandler(existing)
            existing.close()

    target_stream = stream if stream is not None else sys.stderr
    handler = logging.StreamHandler(target_stream)
    handler.setLevel(resolved_level)
    setattr(handler, _MANAGED_HANDLER_ATTR, True)

    formatter: logging.Formatter = (
        StructuredJsonFormatter()
        if resolved_format == LogFormat.STRUCTURED
        else HumanReadableFormatter()
    )
    handler.setFormatter(formatter)

    if redact_sensitive:
        handler.addFilter(SensitiveDataFilter())

    logger.addHandler(handler)
    return logger


__all__ = [
    "HumanReadableFormatter",
    "SensitiveDataFilter",
    "StructuredJsonFormatter",
    "configure_logging",
    "get_logger",
    "normalize_logger_name",
    "redact_sensitive_data",
    "redact_sensitive_text",
]
