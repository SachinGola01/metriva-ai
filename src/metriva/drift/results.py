"""Structured JSON-safe Pydantic v2 result contracts for Drift Detection."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import uuid4

from pydantic import Field, field_validator

from metriva.core.enums import SeverityLevel, TaskType
from metriva.core.models import (
    DatasetMetadata,
    MetrivaDomainModel,
    ModelMetadata,
    Recommendation,
)
from metriva.core.validation import validate_finite_float, validate_timezone_aware
from metriva.drift.config import DriftConfig, MultipleComparisonMethod
from metriva.robustness.results import ModelTestFinding


def _opt_finite(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    return validate_finite_float(value, name)


class FeatureDriftResult(MetrivaDomainModel):
    """Feature-level drift statistics between reference and current datasets."""

    feature: str
    dtype: str
    reference_count: int = Field(ge=0)
    current_count: int = Field(ge=0)
    reference_missing_rate: float = Field(ge=0.0, le=1.0)
    current_missing_rate: float = Field(ge=0.0, le=1.0)
    missing_rate_delta: float = Field(ge=0.0, le=1.0)
    psi: float | None = Field(default=None, ge=0.0)
    js_divergence: float | None = Field(default=None, ge=0.0, le=1.0)
    ks_statistic: float | None = Field(default=None, ge=0.0, le=1.0)
    chi2_statistic: float | None = Field(default=None, ge=0.0)
    p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    adjusted_p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    drifted: bool = False
    drift_reasons: list[str] = Field(default_factory=list)
    severity: SeverityLevel = SeverityLevel.LOW
    small_sample_warning: bool = False
    skipped_reason: str | None = None

    @field_validator("reference_missing_rate", "current_missing_rate", "missing_rate_delta")
    @classmethod
    def _check_rates(cls, value: float) -> float:
        return validate_finite_float(value, "missing_rate")

    @field_validator(
        "psi",
        "js_divergence",
        "ks_statistic",
        "chi2_statistic",
        "p_value",
        "adjusted_p_value",
    )
    @classmethod
    def _check_opt_stats(cls, value: float | None) -> float | None:
        return _opt_finite(value, "feature_drift_stat")


class DataDriftReport(MetrivaDomainModel):
    """Dataset-level and feature-level input data drift summary."""

    reference_sample_count: int = Field(ge=0)
    current_sample_count: int = Field(ge=0)
    tested_feature_count: int = Field(ge=0)
    drifted_feature_count: int = Field(ge=0)
    drifted_feature_share: float = Field(ge=0.0, le=1.0)
    dataset_drifted: bool = False
    overall_psi_mean: float | None = Field(default=None, ge=0.0)
    feature_results: list[FeatureDriftResult] = Field(default_factory=list)
    drifted_features: list[str] = Field(default_factory=list)
    missing_rate_drifted_features: list[str] = Field(default_factory=list)
    multiple_comparison_method: MultipleComparisonMethod = (
        MultipleComparisonMethod.BENJAMINI_HOCHBERG
    )
    warnings: list[str] = Field(default_factory=list)

    @field_validator("drifted_feature_share")
    @classmethod
    def _check_share(cls, value: float) -> float:
        return validate_finite_float(value, "drifted_feature_share")

    @field_validator("overall_psi_mean")
    @classmethod
    def _check_psi_mean(cls, value: float | None) -> float | None:
        return _opt_finite(value, "overall_psi_mean")


class PredictionDriftReport(MetrivaDomainModel):
    """Prediction and optional predicted-probability drift summary."""

    available: bool = False
    unavailable_reason: str | None = None
    task_type: TaskType | None = None
    reference_mean: float | None = None
    current_mean: float | None = None
    psi: float | None = Field(default=None, ge=0.0)
    js_divergence: float | None = Field(default=None, ge=0.0, le=1.0)
    ks_statistic: float | None = Field(default=None, ge=0.0, le=1.0)
    chi2_statistic: float | None = Field(default=None, ge=0.0)
    p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    drifted: bool = False
    class_distribution_reference: dict[str, float] = Field(default_factory=dict)
    class_distribution_current: dict[str, float] = Field(default_factory=dict)
    probability_drift_psi: float | None = Field(default=None, ge=0.0)
    probability_drift_ks: float | None = Field(default=None, ge=0.0, le=1.0)
    probability_drift_p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)

    @field_validator(
        "reference_mean",
        "current_mean",
        "psi",
        "js_divergence",
        "ks_statistic",
        "chi2_statistic",
        "p_value",
        "probability_drift_psi",
        "probability_drift_ks",
        "probability_drift_p_value",
    )
    @classmethod
    def _check_opt_pred_stats(cls, value: float | None) -> float | None:
        return _opt_finite(value, "prediction_drift_stat")


class ConceptDriftReport(MetrivaDomainModel):
    """Labeled concept/relationship drift and performance degradation comparison."""

    available: bool = False
    unavailable_reason: str | None = None
    primary_metric: str | None = None
    reference_metric: float | None = None
    current_metric: float | None = None
    performance_degradation: float | None = None
    relative_degradation_pct: float | None = None
    target_psi: float | None = Field(default=None, ge=0.0)
    relationship_shift_features: list[str] = Field(default_factory=list)
    feature_target_association_deltas: dict[str, float] = Field(default_factory=dict)
    concept_drift_suspected: bool = False
    severity: SeverityLevel = SeverityLevel.LOW
    warnings: list[str] = Field(default_factory=list)

    @field_validator(
        "reference_metric",
        "current_metric",
        "performance_degradation",
        "relative_degradation_pct",
        "target_psi",
    )
    @classmethod
    def _check_opt_concept_stats(cls, value: float | None) -> float | None:
        return _opt_finite(value, "concept_drift_stat")

    @field_validator("feature_target_association_deltas")
    @classmethod
    def _check_assoc_deltas(cls, value: dict[str, float]) -> dict[str, float]:
        return {k: validate_finite_float(v, f"assoc_delta[{k}]") for k, v in value.items()}


class DriftScoreBreakdown(MetrivaDomainModel):
    """Transparent 0-100 drift severity and stability scoring with limitations."""

    drift_severity_score: float = Field(ge=0.0, le=100.0)
    stability_score: float = Field(ge=0.0, le=100.0)
    data_drift_component: float = Field(ge=0.0, le=100.0)
    prediction_drift_component: float | None = Field(default=None, ge=0.0, le=100.0)
    concept_drift_component: float | None = Field(default=None, ge=0.0, le=100.0)
    methodology_explanation: str
    limitations: list[str] = Field(default_factory=list)

    @field_validator(
        "drift_severity_score",
        "stability_score",
        "data_drift_component",
    )
    @classmethod
    def _check_required_scores(cls, value: float) -> float:
        return validate_finite_float(value, "drift_score")

    @field_validator("prediction_drift_component", "concept_drift_component")
    @classmethod
    def _check_opt_scores(cls, value: float | None) -> float | None:
        return _opt_finite(value, "drift_score_component")


class DriftResult(MetrivaDomainModel):
    """Complete JSON-safe output contract from DriftDetectionEngine."""

    drift_id: str = Field(default_factory=lambda: str(uuid4()))
    model_metadata: ModelMetadata | None = None
    reference_dataset_metadata: DatasetMetadata | None = None
    current_dataset_metadata: DatasetMetadata | None = None
    config: DriftConfig
    data_drift: DataDriftReport
    prediction_drift: PredictionDriftReport
    concept_drift: ConceptDriftReport
    score: DriftScoreBreakdown
    findings: list[ModelTestFinding] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    statistical_limitations: list[str] = Field(default_factory=list)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    detected_at: datetime

    @field_validator("duration_seconds")
    @classmethod
    def _check_dur(cls, value: float) -> float:
        return validate_finite_float(value, "duration_seconds")

    @field_validator("detected_at")
    @classmethod
    def _check_ts(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "detected_at")

    def summary(self) -> str:
        """Return a readable summary string for scripts and notebooks."""
        return (
            f"DriftResult | severity={self.score.drift_severity_score:.1f}/100 | "
            f"drifted_features={self.data_drift.drifted_feature_count}/"
            f"{self.data_drift.tested_feature_count} | "
            f"prediction_drifted={self.prediction_drift.drifted} | "
            f"concept_suspected={self.concept_drift.concept_drift_suspected}"
        )


__all__ = [
    "ConceptDriftReport",
    "DataDriftReport",
    "DriftResult",
    "DriftScoreBreakdown",
    "FeatureDriftResult",
    "PredictionDriftReport",
]
