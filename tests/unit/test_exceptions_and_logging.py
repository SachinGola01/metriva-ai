"""Unit tests for the MetrivaAI exception hierarchy and structured logging."""

from __future__ import annotations

import io
import json
import logging

import pytest

from metriva.core import (
    AdapterError,
    ConfigurationError,
    DatasetError,
    EvaluationError,
    LogFormat,
    LogLevel,
    MetrivaError,
    ModelError,
    ModelLoadError,
    OptimizationError,
    ReportingError,
    SecurityError,
    StorageError,
    UnsupportedModelError,
    ValidationError,
    configure_logging,
    get_logger,
)
from metriva.core.constants import REDACTED_PLACEHOLDER


@pytest.mark.unit
@pytest.mark.parametrize(
    ("exc_cls", "parent_cls"),
    [
        (ConfigurationError, MetrivaError),
        (ValidationError, MetrivaError),
        (ModelError, MetrivaError),
        (ModelLoadError, ModelError),
        (UnsupportedModelError, ModelError),
        (DatasetError, MetrivaError),
        (EvaluationError, MetrivaError),
        (AdapterError, MetrivaError),
        (SecurityError, MetrivaError),
        (OptimizationError, MetrivaError),
        (ReportingError, MetrivaError),
        (StorageError, MetrivaError),
    ],
)
def test_exception_inheritance_and_chaining(
    exc_cls: type[MetrivaError],
    parent_cls: type[MetrivaError],
) -> None:
    """Verify full exception hierarchy, inheritance, and exception chaining."""
    root_cause = OSError("disk read failure")
    err = exc_cls(
        "Operation failed",
        context={"api_key": "super-secret-value", "stage": "load"},
        cause=root_cause,
    )
    assert isinstance(err, parent_cls)
    assert isinstance(err, MetrivaError)
    assert err.__cause__ is root_cause
    assert err.context["api_key"] == REDACTED_PLACEHOLDER
    assert err.context["stage"] == "load"

    payload = err.to_dict()
    assert payload["error_type"] == exc_cls.__name__
    assert payload["cause_type"] == "OSError"
    assert "super-secret-value" not in json.dumps(payload)


@pytest.mark.unit
def test_exception_chaining_with_raise_from() -> None:
    """Verify Python `raise ... from exc` preserves original cause cleanly."""
    original = ValueError("bad value")
    with pytest.raises(EvaluationError) as exc_info:
        try:
            raise original
        except ValueError as exc:
            raise EvaluationError("Evaluation aborted") from exc

    assert exc_info.value.__cause__ is original
    assert "[METRIVA_EVALUATION_ERROR]" in str(exc_info.value)


@pytest.mark.unit
def test_logging_initialization_no_duplicates_and_root_untouched() -> None:
    """Verify repeated configure_logging calls never stack handlers or mutate root logger."""
    root_logger = logging.getLogger()
    root_level_before = root_logger.level
    root_handlers_before = list(root_logger.handlers)

    stream = io.StringIO()
    logger_name = "metriva.test_isolated"

    logger = configure_logging(
        level=LogLevel.DEBUG,
        log_format=LogFormat.STRUCTURED,
        logger_name=logger_name,
        stream=stream,
    )
    # Reconfigure repeatedly to verify idempotent handler replacement.
    logger = configure_logging(
        level=LogLevel.INFO,
        log_format=LogFormat.STRUCTURED,
        logger_name=logger_name,
        stream=stream,
    )

    assert len(logger.handlers) == 1
    assert logger.propagate is False
    assert root_logger.level == root_level_before
    assert list(root_logger.handlers) == root_handlers_before

    child = get_logger("test_isolated.sub")
    child.info(
        "Connected with token=my-secret-token and Bearer abc.def.ghi",
        extra={"api_key": "secret-123", "run_id": "run-42"},
    )

    lines = [line for line in stream.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["level"] == "INFO"
    assert record["logger"] == "metriva.test_isolated.sub"
    assert record["context"]["api_key"] == REDACTED_PLACEHOLDER
    assert record["context"]["run_id"] == "run-42"
    assert "my-secret-token" not in record["message"]
    assert "abc.def.ghi" not in record["message"]


@pytest.mark.unit
def test_logging_human_format_output() -> None:
    """Verify human-readable log formatting and secret scrubbing."""
    stream = io.StringIO()
    logger = configure_logging(
        level="INFO",
        log_format=LogFormat.HUMAN,
        logger_name="metriva.test_human",
        stream=stream,
    )
    logger.warning("Auth password=letmein failed", extra={"token": "tok_999"})
    output = stream.getvalue()
    assert "WARNING" in output
    assert "metriva.test_human" in output
    assert "letmein" not in output
    assert "tok_999" not in output
    assert REDACTED_PLACEHOLDER in output
