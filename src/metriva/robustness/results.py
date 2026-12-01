"""Structured JSON-safe Pydantic v2 contracts for robustness and perturbation results."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import uuid4

from pydantic import Field, field_validator

from metriva.core.enums import AuditModule, SeverityLevel
from metriva.core.models import (
    DatasetMetadata,
    MetrivaDomainModel,
    ModelMetadata,
    Recommendation,
)
from metriva.core.validation import validate_finite_float, validate_timezone_aware
from metriva.evaluation.results import EvaluationResult, to_python_scalar
from metriva.robustness.config import (
    PerturbationConfig,
    PerturbationStrategy,
    RobustnessConfig,
)


def _validate_optional_finite(value: float | None, field_name: str) -> float | None:
    if value is None:
        return None
    return validate_finite_float(value, field_name)


class ModelTestFinding(MetrivaDomainModel):
    """Structured diagnostic finding produced by Phase 6 advanced testing engines."""

    finding_id: str = Field(default_factory=lambda: str(uuid4()))
    module: AuditModule
    category: str
    severity: SeverityLevel
    title: str
    description: str
    affected_features: list[str] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)
    recommended_action: str | None = None


class PerturbationFeatureSummary(MetrivaDomainModel):
    """Sensitivity summary for one feature under perturbation experiments."""

    feature: str
    feature_type: str
    strategies_evaluated: list[PerturbationStrategy] = Field(default_factory=list)
    mean_prediction_consistency: float | None = Field(default=None, ge=0.0, le=1.0)
    max_label_flip_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    max_mean_abs_deviation: float | None = Field(default=None, ge=0.0)
    max_probability_shift: float | None = Field(default=None, ge=0.0)
    sensitivity_score: float = Field(ge=0.0, le=1.0)
    highly_sensitive: bool = False

    @field_validator(
        "mean_prediction_consistency",
        "max_label_flip_rate",
        "max_mean_abs_deviation",
        "max_probability_shift",
    )
    @classmethod
    def _check_opt_float(cls, value: float | None) -> float | None:
        return _validate_optional_finite(value, "perturbation_feature_stat")

    @field_validator("sensitivity_score")
    @classmethod
    def _check_sens(cls, value: float) -> float:
        return validate_finite_float(value, "sensitivity_score")


class PerturbationExperimentResult(MetrivaDomainModel):
    """Complete record of one controlled perturbation experiment."""

    experiment_id: str = Field(default_factory=lambda: str(uuid4()))
    perturbation_type: PerturbationStrategy
    feature_affected: str
    intensity: float = Field(gt=0.0)
    sample_count: int = Field(ge=0)
    applied: bool = True
    skipped_reason: str | None = None
    baseline_predictions: list[Any] = Field(default_factory=list)
    perturbed_predictions: list[Any] = Field(default_factory=list)
    predictions_truncated: bool = False
    prediction_consistency: float | None = Field(default=None, ge=0.0, le=1.0)
    label_flip_count: int | None = Field(default=None, ge=0)
    label_flip_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_abs_deviation: float | None = Field(default=None, ge=0.0)
    max_abs_deviation: float | None = Field(default=None, ge=0.0)
    rmse_deviation: float | None = Field(default=None, ge=0.0)
    relative_deviation: float | None = Field(default=None, ge=0.0)
    mean_probability_shift: float | None = Field(default=None, ge=0.0)
    max_probability_shift: float | None = Field(default=None, ge=0.0)
    random_seed: int = Field(ge=0)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("baseline_predictions", "perturbed_predictions", mode="before")
    @classmethod
    def _sanitize_preds(cls, value: list[Any]) -> list[Any]:
        out: list[Any] = []
        for item in value:
            if isinstance(item, list):
                out.append([to_python_scalar(v) for v in item])
            else:
                out.append(to_python_scalar(item))
        return out

    @field_validator(
        "intensity",
    )
    @classmethod
    def _check_intensity(cls, value: float) -> float:
        return validate_finite_float(value, "intensity")

    @field_validator(
        "prediction_consistency",
        "label_flip_rate",
        "mean_abs_deviation",
        "max_abs_deviation",
        "rmse_deviation",
        "relative_deviation",
        "mean_probability_shift",
        "max_probability_shift",
    )
    @classmethod
    def _check_opt_metrics(cls, value: float | None) -> float | None:
        return _validate_optional_finite(value, "perturbation_metric")


class PerturbationAnalysisReport(MetrivaDomainModel):
    """Aggregated perturbation analysis report across strategies and features."""

    analysis_id: str = Field(default_factory=lambda: str(uuid4()))
    model_metadata: ModelMetadata
    dataset_metadata: DatasetMetadata | None = None
    config: PerturbationConfig
    feature_names: list[str] = Field(default_factory=list)
    sample_count: int = Field(ge=0)
    experiments: list[PerturbationExperimentResult] = Field(default_factory=list)
    feature_sensitivities: list[PerturbationFeatureSummary] = Field(default_factory=list)
    most_sensitive_features: list[str] = Field(default_factory=list)
    mean_prediction_consistency: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_label_flip_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_regression_deviation: float | None = Field(default=None, ge=0.0)
    mean_probability_shift: float | None = Field(default=None, ge=0.0)
    prediction_stability_score: float | None = Field(default=None, ge=0.0, le=100.0)
    warnings: list[str] = Field(default_factory=list)
    skipped_scenarios: dict[str, str] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    analyzed_at: datetime

    @field_validator(
        "mean_prediction_consistency",
        "mean_label_flip_rate",
        "mean_regression_deviation",
        "mean_probability_shift",
        "prediction_stability_score",
    )
    @classmethod
    def _check_opt_agg(cls, value: float | None) -> float | None:
        return _validate_optional_finite(value, "perturbation_aggregate")

    @field_validator("duration_seconds")
    @classmethod
    def _check_dur(cls, value: float) -> float:
        return validate_finite_float(value, "duration_seconds")

    @field_validator("analyzed_at")
    @classmethod
    def _check_ts(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "analyzed_at")

    def summary(self) -> str:
        """Return a readable summary string for scripts and notebooks."""
        stab = (
            f"{self.prediction_stability_score:.1f}/100"
            if self.prediction_stability_score is not None
            else "n/a"
        )
        return (
            f"PerturbationAnalysisReport | stability={stab} | "
            f"experiments={len(self.experiments)} | "
            f"sensitive_features={self.most_sensitive_features}"
        )


class RobustnessScenarioResult(MetrivaDomainModel):
    """Baseline vs. perturbed evaluation comparison for one robustness scenario."""

    scenario_id: str = Field(default_factory=lambda: str(uuid4()))
    strategy: PerturbationStrategy
    intensity: float = Field(gt=0.0)
    sample_count: int = Field(ge=0)
    applied: bool = True
    skipped_reason: str | None = None
    primary_metric: str | None = None
    baseline_metric_value: float | None = None
    perturbed_metric_value: float | None = None
    metric_degradation: float | None = None
    relative_degradation_pct: float | None = None
    prediction_consistency: float | None = Field(default=None, ge=0.0, le=1.0)
    label_flip_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_probability_shift: float | None = Field(default=None, ge=0.0)
    scenario_score: float | None = Field(default=None, ge=0.0, le=100.0)

    @field_validator(
        "intensity",
    )
    @classmethod
    def _check_int(cls, value: float) -> float:
        return validate_finite_float(value, "intensity")

    @field_validator(
        "baseline_metric_value",
        "perturbed_metric_value",
        "metric_degradation",
        "relative_degradation_pct",
        "prediction_consistency",
        "label_flip_rate",
        "mean_probability_shift",
        "scenario_score",
    )
    @classmethod
    def _check_opt_vals(cls, value: float | None) -> float | None:
        return _validate_optional_finite(value, "scenario_metric")


class RobustnessScoreBreakdown(MetrivaDomainModel):
    """Transparent 0-100 robustness scoring summary and limitations."""

    overall_score: float = Field(ge=0.0, le=100.0)
    performance_retention_score: float | None = Field(default=None, ge=0.0, le=100.0)
    prediction_consistency_score: float | None = Field(default=None, ge=0.0, le=100.0)
    probability_stability_score: float | None = Field(default=None, ge=0.0, le=100.0)
    weights_used: dict[str, float] = Field(default_factory=dict)
    mean_relative_degradation_pct: float | None = Field(default=None, ge=0.0)
    methodology_explanation: str
    limitations: list[str] = Field(default_factory=list)

    @field_validator("overall_score")
    @classmethod
    def _check_overall(cls, value: float) -> float:
        return validate_finite_float(value, "overall_score")

    @field_validator(
        "performance_retention_score",
        "prediction_consistency_score",
        "probability_stability_score",
        "mean_relative_degradation_pct",
    )
    @classmethod
    def _check_comp(cls, value: float | None) -> float | None:
        return _validate_optional_finite(value, "robustness_score_component")


class RobustnessResult(MetrivaDomainModel):
    """Complete JSON-safe result of model robustness testing."""

    test_id: str = Field(default_factory=lambda: str(uuid4()))
    model_metadata: ModelMetadata
    dataset_metadata: DatasetMetadata | None = None
    config: RobustnessConfig
    baseline_evaluation: EvaluationResult | None = None
    scenarios: list[RobustnessScenarioResult] = Field(default_factory=list)
    perturbation_report: PerturbationAnalysisReport
    score: RobustnessScoreBreakdown
    findings: list[ModelTestFinding] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    skipped_scenarios: dict[str, str] = Field(default_factory=dict)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    tested_at: datetime

    @field_validator("duration_seconds")
    @classmethod
    def _check_dur(cls, value: float) -> float:
        return validate_finite_float(value, "duration_seconds")

    @field_validator("tested_at")
    @classmethod
    def _check_ts(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "tested_at")

    def summary(self) -> str:
        """Return a readable summary string for scripts and notebooks."""
        applied = sum(1 for s in self.scenarios if s.applied)
        return (
            f"RobustnessResult | score={self.score.overall_score:.1f}/100 | "
            f"scenarios_applied={applied}/{len(self.scenarios)} | "
            f"findings={len(self.findings)}"
        )


__all__ = [
    "ModelTestFinding",
    "PerturbationAnalysisReport",
    "PerturbationExperimentResult",
    "PerturbationFeatureSummary",
    "RobustnessResult",
    "RobustnessScenarioResult",
    "RobustnessScoreBreakdown",
]
