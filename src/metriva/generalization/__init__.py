"""Overfitting, Underfitting, Generalization Gap & Learning Curve Detection Engine."""

from __future__ import annotations

from metriva.generalization.analyzer import (
    EvaluatedSplitPair,
    compute_train_test_overlap,
    evaluate_train_and_validation,
)
from metriva.generalization.config import (
    DEFAULT_METRIC_THRESHOLD_PROFILES,
    EvidenceStrength,
    GeneralizationConfig,
    GeneralizationDiagnosis,
    LearningCurveConfig,
    MetricGapThresholds,
)
from metriva.generalization.diagnosis import DiagnosisOutcome, synthesize_diagnosis
from metriva.generalization.engine import GeneralizationEngine
from metriva.generalization.exceptions import GeneralizationError
from metriva.generalization.gap import compute_metric_gap, resolve_metric_thresholds
from metriva.generalization.learning_curves import generate_learning_curves
from metriva.generalization.recommendations import generate_recommendations
from metriva.generalization.results import (
    GeneralizationRecommendation,
    GeneralizationResult,
    LearningCurvePoint,
    LearningCurveReport,
    MetricGapSummary,
    ObservedEvidence,
    PossibleCause,
)

__all__ = [
    "DEFAULT_METRIC_THRESHOLD_PROFILES",
    "DiagnosisOutcome",
    "EvaluatedSplitPair",
    "EvidenceStrength",
    "GeneralizationConfig",
    "GeneralizationDiagnosis",
    "GeneralizationEngine",
    "GeneralizationError",
    "GeneralizationRecommendation",
    "GeneralizationResult",
    "LearningCurveConfig",
    "LearningCurvePoint",
    "LearningCurveReport",
    "MetricGapSummary",
    "MetricGapThresholds",
    "ObservedEvidence",
    "PossibleCause",
    "compute_metric_gap",
    "compute_train_test_overlap",
    "evaluate_train_and_validation",
    "generate_learning_curves",
    "generate_recommendations",
    "resolve_metric_thresholds",
    "synthesize_diagnosis",
]
