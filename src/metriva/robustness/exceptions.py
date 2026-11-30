"""Exceptions for MetrivaAI robustness testing and perturbation analysis."""

from __future__ import annotations

from metriva.core.exceptions import EvaluationError, ValidationError


class RobustnessError(EvaluationError):
    """Raised when robustness testing fails unexpectedly."""

    default_code = "METRIVA_ROBUSTNESS_ERROR"


class PerturbationError(ValidationError):
    """Raised when perturbation configuration or input transformation is invalid."""

    default_code = "METRIVA_PERTURBATION_ERROR"


__all__ = [
    "PerturbationError",
    "RobustnessError",
]
