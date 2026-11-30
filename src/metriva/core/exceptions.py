"""Centralized exception hierarchy for the MetrivaAI Core Engine."""

from __future__ import annotations

from typing import Any

from metriva.core.constants import REDACTED_PLACEHOLDER, SENSITIVE_KEY_FRAGMENTS


def _is_sensitive_key(key: str) -> bool:
    """Return True if a context key name indicates sensitive data."""
    lowered = key.strip().lower()
    return any(fragment in lowered for fragment in SENSITIVE_KEY_FRAGMENTS)


def _sanitize_context(value: Any) -> Any:
    """Recursively redact sensitive keys from error context payloads."""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if _is_sensitive_key(key_str):
                sanitized[key_str] = REDACTED_PLACEHOLDER
            else:
                sanitized[key_str] = _sanitize_context(item)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [_sanitize_context(item) for item in value]
    return value


class MetrivaError(Exception):
    """Base exception for all MetrivaAI errors."""

    default_code: str = "METRIVA_ERROR"

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        context: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        self.message: str = message.strip() or self.__class__.__name__
        self.error_code: str = error_code or self.default_code
        self.context: dict[str, Any] = _sanitize_context(context or {})
        super().__init__(self.message)
        if cause is not None and self.__cause__ is None:
            self.__cause__ = cause

    def __str__(self) -> str:
        return f"[{self.error_code}] {self.message}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize exception details into a JSON-safe, redacted dictionary."""
        payload: dict[str, Any] = {
            "error_type": self.__class__.__name__,
            "error_code": self.error_code,
            "message": self.message,
        }
        if self.context:
            payload["context"] = self.context
        if self.__cause__ is not None:
            payload["cause_type"] = type(self.__cause__).__name__
        return payload


class ConfigurationError(MetrivaError):
    """Raised when MetrivaAI configuration is missing, malformed, or invalid."""

    default_code = "METRIVA_CONFIGURATION_ERROR"


class ValidationError(MetrivaError):
    """Raised when domain models or inputs fail semantic validation."""

    default_code = "METRIVA_VALIDATION_ERROR"


class ModelError(MetrivaError):
    """Base exception for model metadata, loading, and inference failures."""

    default_code = "METRIVA_MODEL_ERROR"


class ModelLoadError(ModelError):
    """Raised when a serialized model artifact cannot be loaded."""

    default_code = "METRIVA_MODEL_LOAD_ERROR"


class UnsupportedModelError(ModelError):
    """Raised when a model format, framework, or capability is unsupported."""

    default_code = "METRIVA_UNSUPPORTED_MODEL_ERROR"


class DatasetError(MetrivaError):
    """Raised when a dataset descriptor, schema, or source is invalid."""

    default_code = "METRIVA_DATASET_ERROR"


class EvaluationError(MetrivaError):
    """Raised when evaluation metric computation or execution fails."""

    default_code = "METRIVA_EVALUATION_ERROR"


class AdapterError(MetrivaError):
    """Raised when a framework adapter encounters a contract or runtime error."""

    default_code = "METRIVA_ADAPTER_ERROR"


class SecurityError(MetrivaError):
    """Raised when a security policy, path guard, or trust check fails."""

    default_code = "METRIVA_SECURITY_ERROR"


class OptimizationError(MetrivaError):
    """Raised when an optimization experiment configuration or run fails."""

    default_code = "METRIVA_OPTIMIZATION_ERROR"


class ReportingError(MetrivaError):
    """Raised when report generation or export fails."""

    default_code = "METRIVA_REPORTING_ERROR"


class StorageError(MetrivaError):
    """Raised when local artifact or metadata persistence fails."""

    default_code = "METRIVA_STORAGE_ERROR"


__all__ = [
    "AdapterError",
    "ConfigurationError",
    "DatasetError",
    "EvaluationError",
    "MetrivaError",
    "ModelError",
    "ModelLoadError",
    "OptimizationError",
    "ReportingError",
    "SecurityError",
    "StorageError",
    "UnsupportedModelError",
    "ValidationError",
]
