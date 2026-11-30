"""Evaluation-engine exceptions built on Phase 2 core exception contracts."""

from __future__ import annotations

from metriva.core.exceptions import (
    DatasetError,
    EvaluationError,
    UnsupportedModelError,
    ValidationError,
)


class MetricRegistrationError(EvaluationError):
    """Raised when registering or resolving a metric in MetricRegistry fails."""

    default_code = "METRIVA_METRIC_REGISTRATION_ERROR"


class UndefinedMetricError(EvaluationError):
    """Raised when a requested metric is mathematically undefined and strict mode is enabled."""

    default_code = "METRIVA_UNDEFINED_METRIC_ERROR"


__all__ = [
    "DatasetError",
    "EvaluationError",
    "MetricRegistrationError",
    "UndefinedMetricError",
    "UnsupportedModelError",
    "ValidationError",
]
