"""Structured JSON-safe Pydantic v2 contracts for Overfitting & Underfitting Detection."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import uuid4

from pydantic import Field, field_validator

from metriva.core.enums import AuditStatus, RecommendationCategory, SeverityLevel, TaskType
from metriva.core.models import MetrivaDomainModel, ModelMetadata, Recommendation
from metriva.core.validation import (
    validate_finite_float,
    validate_non_empty_string,
    validate_timezone_aware,
)
from metriva.evaluation.metrics import OptimizationDirection
from metriva.evaluation.results import EvaluationResult
from metriva.generalization.config import EvidenceStrength, GeneralizationDiagnosis


def _opt_finite(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    return validate_finite_float(value, name)


class MetricGapSummary(MetrivaDomainModel):
    """Direction-aware training vs validation generalization gap for one metric."""

    metric_id: str
    optimization_direction: OptimizationDirection
    train_score: float | None = None
    validation_score: float | None = None
    raw_difference: float | None = None
    generalization_gap: float | None = None
    absolute_gap: float | None = Field(default=None, ge=0.0)
    relative_gap: float | None = None
    significant_gap: bool = False
    severity: SeverityLevel = SeverityLevel.LOW
    explanation: str
    threshold_used: dict[str, float | None] = Field(default_factory=dict)

    @field_validator(
        "train_score",
        "validation_score",
        "raw_difference",
        "generalization_gap",
        "absolute_gap",
        "relative_gap",
    )
    @classmethod
    def _check_finite_opt(cls, value: float | None) -> float | None:
        return _opt_finite(value, "metric_gap_value")

    @field_validator("metric_id", "explanation")
    @classmethod
    def _check_non_empty(cls, value: str) -> str:
        return validate_non_empty_string(value, "metric_gap_field")


class LearningCurvePoint(MetrivaDomainModel):
    """Measured learning-curve scores at one deterministic training subset size."""

    subset_fraction: float | None = Field(default=None, gt=0.0, le=1.0)
    train_size: int = Field(ge=1)
    train_score: float | None = None
    validation_score: float | None = None
    train_std: float | None = Field(default=None, ge=0.0)
    validation_std: float | None = Field(default=None, ge=0.0)
    generalization_gap: float | None = None
    fold_validation_scores: list[float] = Field(default_factory=list)

    @field_validator(
        "subset_fraction",
        "train_score",
        "validation_score",
        "train_std",
        "validation_std",
        "generalization_gap",
    )
    @classmethod
    def _check_opt_float(cls, value: float | None) -> float | None:
        return _opt_finite(value, "learning_curve_point_value")

    @field_validator("fold_validation_scores")
    @classmethod
    def _check_fold_scores(cls, value: list[float]) -> list[float]:
        return [validate_finite_float(item, "fold_validation_score") for item in value]


class LearningCurveReport(MetrivaDomainModel):
    """Learning-curve analysis across progressively larger training subsets."""

    supported: bool = False
    executed: bool = False
    reason: str | None = None
    metric_id: str
    optimization_direction: OptimizationDirection
    points: list[LearningCurvePoint] = Field(default_factory=list)
    train_trend: str | None = None
    validation_trend: str | None = None
    gap_trend: str | None = None
    validation_score_std: float | None = Field(default=None, ge=0.0)
    mean_validation_score: float | None = None
    warnings: list[str] = Field(default_factory=list)

    @field_validator("validation_score_std", "mean_validation_score")
    @classmethod
    def _check_stats(cls, value: float | None) -> float | None:
        return _opt_finite(value, "learning_curve_stat")


class ObservedEvidence(MetrivaDomainModel):
    """Directly measured quantitative or structural observation backing diagnosis."""

    evidence_id: str
    category: str
    summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)


class PossibleCause(MetrivaDomainModel):
    """Evidence-linked candidate explanation (explicitly not claimed as proven unless measured)."""

    cause_id: str
    title: str
    explanation: str
    evidence_strength: EvidenceStrength
    supporting_evidence: list[str] = Field(default_factory=list)
    is_directly_measured: bool = False


class GeneralizationRecommendation(MetrivaDomainModel):
    """Prioritized, actionable recommendation derived from diagnosis & observed evidence."""

    recommendation_id: str = Field(default_factory=lambda: str(uuid4()))
    priority: SeverityLevel
    title: str
    reason: str
    supporting_evidence: list[str] = Field(default_factory=list)
    expected_benefit: str
    suggested_action: str
    category: RecommendationCategory = RecommendationCategory.MODEL_PERFORMANCE

    def to_core_recommendation(self) -> Recommendation:
        """Convert to canonical Phase 2 Recommendation contract."""
        return Recommendation(
            recommendation_id=self.recommendation_id,
            title=self.title,
            description=self.reason,
            category=self.category,
            severity=self.priority,
            evidence={"supporting_evidence": self.supporting_evidence},
            suggested_action=self.suggested_action,
            expected_impact=self.expected_benefit,
        )


class GeneralizationResult(MetrivaDomainModel):
    """Complete JSON-safe result contract for Overfitting & Underfitting Detection."""

    analysis_id: str = Field(default_factory=lambda: str(uuid4()))
    status: AuditStatus
    model_metadata: ModelMetadata
    task_type: TaskType
    primary_metric: str
    metrics_evaluated: list[str] = Field(default_factory=list)
    training_evaluation: EvaluationResult | None = None
    validation_evaluation: EvaluationResult | None = None
    training_score: float | None = None
    validation_score: float | None = None
    generalization_gap: MetricGapSummary | None = None
    additional_metric_gaps: dict[str, MetricGapSummary] = Field(default_factory=dict)
    diagnosis: GeneralizationDiagnosis
    diagnosis_confidence: EvidenceStrength
    diagnosis_rationale: str
    severity: SeverityLevel
    learning_curve: LearningCurveReport | None = None
    observed_evidence: list[ObservedEvidence] = Field(default_factory=list)
    possible_causes: list[PossibleCause] = Field(default_factory=list)
    recommendations: list[GeneralizationRecommendation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    unsupported_capabilities: dict[str, str] = Field(default_factory=dict)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    analyzed_at: datetime

    @field_validator("training_score", "validation_score")
    @classmethod
    def _check_scores(cls, value: float | None) -> float | None:
        return _opt_finite(value, "generalization_score")

    @field_validator("duration_seconds")
    @classmethod
    def _check_duration(cls, value: float) -> float:
        return validate_finite_float(value, "duration_seconds")

    @field_validator("analyzed_at")
    @classmethod
    def _check_timestamp(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "analyzed_at")

    def summary(self) -> str:
        """Return a readable multi-line summary of generalization diagnosis and gaps."""
        tr_str = f"{self.training_score:.4f}" if self.training_score is not None else "n/a"
        va_str = f"{self.validation_score:.4f}" if self.validation_score is not None else "n/a"
        gap_str = (
            f"{self.generalization_gap.generalization_gap:+.4f}"
            if self.generalization_gap is not None
            and self.generalization_gap.generalization_gap is not None
            else "n/a"
        )
        lc_str = (
            f"executed ({len(self.learning_curve.points)} points)"
            if self.learning_curve is not None and self.learning_curve.executed
            else (
                self.learning_curve.reason
                if self.learning_curve is not None and self.learning_curve.reason
                else "not run"
            )
        )
        return (
            f"GeneralizationResult [{self.diagnosis.value.upper()} | "
            f"severity={self.severity.value}, confidence={self.diagnosis_confidence.value}]\n"
            f"  Task: {self.task_type.value} | Primary metric: {self.primary_metric}\n"
            f"  Train score: {tr_str} | Validation score: {va_str} | Gap: {gap_str}\n"
            f"  Learning curve: {lc_str}\n"
            f"  Causes: {len(self.possible_causes)} | Recommendations: {len(self.recommendations)}"
        )


__all__ = [
    "GeneralizationRecommendation",
    "GeneralizationResult",
    "LearningCurvePoint",
    "LearningCurveReport",
    "MetricGapSummary",
    "ObservedEvidence",
    "PossibleCause",
]
