"""Automatic Multi-Model Comparison Engine for MetrivaAI."""

from __future__ import annotations

from metriva.comparison.config import (
    BusinessConstraints,
    ComparisonConfig,
    RankingWeights,
    SoftPreferences,
)
from metriva.comparison.engine import ModelComparisonEngine
from metriva.comparison.exceptions import ComparisonError
from metriva.comparison.results import (
    ConstraintCheckItem,
    DimensionScoreBreakdown,
    MetricComparisonEntry,
    ModelCandidateRecord,
    ModelComparisonResult,
    ModelConstraintEvaluation,
    ModelExecutionStatus,
    RankedModelEntry,
    WinnerRecommendation,
)

__all__ = [
    "BusinessConstraints",
    "ComparisonConfig",
    "ComparisonError",
    "ConstraintCheckItem",
    "DimensionScoreBreakdown",
    "MetricComparisonEntry",
    "ModelCandidateRecord",
    "ModelComparisonEngine",
    "ModelComparisonResult",
    "ModelConstraintEvaluation",
    "ModelExecutionStatus",
    "RankedModelEntry",
    "RankingWeights",
    "SoftPreferences",
    "WinnerRecommendation",
]
