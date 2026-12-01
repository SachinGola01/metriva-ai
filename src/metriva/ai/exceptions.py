"""Typed exceptions for the MetrivaAI Improvement Advisor and Model Health Score."""

from __future__ import annotations

from metriva.core.exceptions import MetrivaError


class AdvisorError(MetrivaError):
    """Raised when improvement recommendation analysis encounters invalid inputs."""

    error_code = "METRIVA_ADVISOR_ERROR"


class HealthScoreError(MetrivaError):
    """Raised when Model Health Score configuration or calculation fails."""

    error_code = "METRIVA_HEALTH_SCORE_ERROR"


__all__ = ["AdvisorError", "HealthScoreError"]
