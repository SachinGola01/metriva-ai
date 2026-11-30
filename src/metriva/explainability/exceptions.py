"""Exceptions for MetrivaAI Model Explainability Engine."""

from __future__ import annotations

from metriva.core.exceptions import MetrivaError


class ExplainabilityError(MetrivaError):
    """Raised when model explainability execution or configuration fails."""

    default_code = "METRIVA_EXPLAINABILITY_ERROR"


__all__ = ["ExplainabilityError"]
