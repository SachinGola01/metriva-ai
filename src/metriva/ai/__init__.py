"""Rule-based Improvement Advisor and multi-dimension Model Health Score engines."""

from __future__ import annotations

from metriva.ai.advisor import ImprovementAdvisorEngine
from metriva.ai.config import (
    AdvisorConfig,
    AdvisorThresholds,
    HealthScoreConfig,
    HealthStatus,
    HealthThresholds,
    HealthWeights,
    ImplementationDifficulty,
    RecommendationPriority,
)
from metriva.ai.exceptions import AdvisorError, HealthScoreError
from metriva.ai.health import ModelHealthEngine, classify_health_status
from metriva.ai.providers import AdvisorNarrativeProvider, RuleBasedNarrativeProvider
from metriva.ai.results import (
    AdvisorRecommendation,
    AdvisorResult,
    DetectedIssue,
    EvidenceItem,
    HealthDimensionScore,
    IssueCategory,
    ModelHealthResult,
    RootCauseCandidate,
)

__all__ = [
    "AdvisorConfig",
    "AdvisorError",
    "AdvisorNarrativeProvider",
    "AdvisorRecommendation",
    "AdvisorResult",
    "AdvisorThresholds",
    "DetectedIssue",
    "EvidenceItem",
    "HealthDimensionScore",
    "HealthScoreConfig",
    "HealthScoreError",
    "HealthStatus",
    "HealthThresholds",
    "HealthWeights",
    "ImplementationDifficulty",
    "ImprovementAdvisorEngine",
    "IssueCategory",
    "ModelHealthEngine",
    "ModelHealthResult",
    "RecommendationPriority",
    "RootCauseCandidate",
    "RuleBasedNarrativeProvider",
    "classify_health_status",
]
