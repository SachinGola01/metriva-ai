"""Domain exceptions for MetrivaAI Phase 13 Deployment Readiness & Performance Testing."""

from __future__ import annotations

from metriva.core.exceptions import MetrivaError


class DeploymentAssessmentError(MetrivaError):
    """Raised when deployment readiness assessment encounters an unrecoverable error."""

    default_code = "METRIVA_DEPLOYMENT_ERROR"


__all__ = ["DeploymentAssessmentError"]
