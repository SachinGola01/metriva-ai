"""Exceptions for the MetrivaAI Overfitting & Underfitting Detection Engine."""

from __future__ import annotations

from metriva.core.exceptions import EvaluationError


class GeneralizationError(EvaluationError):
    """Raised when generalization analysis or learning-curve execution fails."""

    default_code = "METRIVA_GENERALIZATION_ERROR"


__all__ = ["GeneralizationError"]
