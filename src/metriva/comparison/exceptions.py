"""Typed exceptions raised by the MetrivaAI Automatic Model Comparison Engine."""

from __future__ import annotations

from metriva.core.exceptions import MetrivaError


class ComparisonError(MetrivaError):
    """Raised when multi-model comparison configuration or execution fails."""

    error_code = "METRIVA_COMPARISON_ERROR"
