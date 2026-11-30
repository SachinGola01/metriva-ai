"""Exceptions for MetrivaAI Model & Data Drift Detection."""

from __future__ import annotations

from metriva.core.exceptions import MetrivaError


class DriftDetectionError(MetrivaError):
    """Raised when drift detection inputs or configuration are invalid."""

    default_code = "METRIVA_DRIFT_DETECTION_ERROR"


__all__ = ["DriftDetectionError"]
