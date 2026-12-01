"""Structured, JSON-safe evaluation result contracts."""

from __future__ import annotations

import math
from datetime import datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import Field, field_validator

from metriva.core.enums import TaskType
from metriva.core.models import DatasetMetadata, MetrivaDomainModel, ModelMetadata
from metriva.core.validation import (
    validate_finite_float,
    validate_non_empty_string,
    validate_timezone_aware,
)


def to_python_scalar(value: Any) -> str | int | float | bool:
    """Convert NumPy or Python scalars into JSON-safe native Python primitives."""
    if hasattr(value, "item") and callable(value.item):
        value = value.item()
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float value is not JSON-serializable: {value!r}")
        return float(value)
    return str(value)


class MetricStatus(str, Enum):
    """Computation status of an individual metric."""

    COMPUTED = "computed"
    UNDEFINED = "undefined"
    SKIPPED = "skipped"


class MetricMetadataEntry(MetrivaDomainModel):
    """Metadata describing a metric and its computation outcome."""

    metric_id: str
    display_name: str
    description: str
    optimization_direction: str
    required_prediction_type: str
    status: MetricStatus
    reason: str | None = None


class ConfusionMatrixResult(MetrivaDomainModel):
    """Structured confusion matrix with optional normalization."""

    labels: list[str | int | float | bool]
    matrix: list[list[int]]
    normalized_matrix: list[list[float]] | None = None
    normalization: str | None = None

    @field_validator("labels", mode="before")
    @classmethod
    def _normalize_labels(cls, value: list[Any]) -> list[str | int | float | bool]:
        return [to_python_scalar(item) for item in value]


class CalibrationCurveData(MetrivaDomainModel):
    """Reliability diagram / calibration curve binning output."""

    strategy: str
    n_bins: int = Field(ge=1)
    bin_edges: list[float]
    prob_true: list[float | None]
    prob_pred: list[float | None]
    bin_counts: list[int]

    @field_validator("bin_edges")
    @classmethod
    def _validate_edges(cls, value: list[float]) -> list[float]:
        return [validate_finite_float(item, "bin_edges") for item in value]

    @field_validator("prob_true", "prob_pred")
    @classmethod
    def _validate_probs(cls, value: list[float | None]) -> list[float | None]:
        return [
            None if item is None else validate_finite_float(item, "calibration_prob")
            for item in value
        ]


class BinaryCurveData(MetrivaDomainModel):
    """Curve coordinates (ROC or Precision-Recall) for binary probability evaluation."""

    curve_type: str
    x_label: str
    y_label: str
    x_values: list[float]
    y_values: list[float]
    thresholds: list[float] = Field(default_factory=list)
    area_under_curve: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("x_values", "y_values", "thresholds")
    @classmethod
    def _validate_curve_points(cls, value: list[float]) -> list[float]:
        return [validate_finite_float(item, "curve_point") for item in value]

    @field_validator("area_under_curve")
    @classmethod
    def _validate_auc(cls, value: float | None) -> float | None:
        if value is None:
            return None
        return validate_finite_float(value, "area_under_curve")


class ProbabilityEvaluationSummary(MetrivaDomainModel):
    """Probability validation, scoring, and calibration diagnostics."""

    available: bool
    n_classes: int | None = None
    class_labels: list[str | int | float | bool] = Field(default_factory=list)
    brier_score: float | None = None
    log_loss: float | None = None
    expected_calibration_error: float | None = None
    calibration_curve: CalibrationCurveData | None = None
    roc_curve: BinaryCurveData | None = None
    pr_curve: BinaryCurveData | None = None
    warnings: list[str] = Field(default_factory=list)
    unavailable_reason: str | None = None

    @field_validator("class_labels", mode="before")
    @classmethod
    def _normalize_class_labels(cls, value: list[Any]) -> list[str | int | float | bool]:
        return [to_python_scalar(item) for item in value]

    @field_validator("brier_score", "log_loss", "expected_calibration_error")
    @classmethod
    def _validate_scores(cls, value: float | None) -> float | None:
        if value is None:
            return None
        return validate_finite_float(value, "probability_score")


class PredictionSummary(MetrivaDomainModel):
    """Compact summary of model outputs produced during evaluation."""

    sample_count: int = Field(ge=1)
    prediction_shape: list[int]
    target_shape: list[int] | None = None
    has_probabilities: bool = False
    has_decision_scores: bool = False
    unique_predicted_labels: list[str | int | float | bool] = Field(default_factory=list)
    summary_stats: dict[str, float] = Field(default_factory=dict)

    @field_validator("unique_predicted_labels", mode="before")
    @classmethod
    def _normalize_unique_labels(cls, value: list[Any]) -> list[str | int | float | bool]:
        return [to_python_scalar(item) for item in value]

    @field_validator("summary_stats")
    @classmethod
    def _validate_summary_stats(cls, value: dict[str, float]) -> dict[str, float]:
        return {
            validate_non_empty_string(k, "summary_stats"): validate_finite_float(
                v, f"summary_stats[{k}]"
            )
            for k, v in value.items()
        }


class EvaluationResult(MetrivaDomainModel):
    """Canonical structured result emitted by ``EvaluationEngine.evaluate``."""

    evaluation_id: str = Field(default_factory=lambda: str(uuid4()))
    task_type: TaskType
    metrics: dict[str, float | None] = Field(default_factory=dict)
    undefined_metrics: dict[str, str] = Field(default_factory=dict)
    metric_metadata: dict[str, MetricMetadataEntry] = Field(default_factory=dict)
    confusion_matrix: ConfusionMatrixResult | None = None
    class_labels: list[str | int | float | bool] = Field(default_factory=list)
    prediction_summary: PredictionSummary
    sample_count: int = Field(ge=1)
    excluded_sample_count: int = Field(default=0, ge=0)
    probability_summary: ProbabilityEvaluationSummary | None = None
    warnings: list[str] = Field(default_factory=list)
    duration_seconds: float = Field(ge=0.0)
    evaluated_at: datetime
    model_metadata: ModelMetadata | None = None
    dataset_metadata: DatasetMetadata | None = None

    @field_validator("metrics")
    @classmethod
    def _validate_metric_values(
        cls, value: dict[str, float | None]
    ) -> dict[str, float | None]:
        cleaned: dict[str, float | None] = {}
        for key, score in value.items():
            name = validate_non_empty_string(key, "metrics")
            cleaned[name] = (
                None if score is None else validate_finite_float(score, f"metrics[{name}]")
            )
        return cleaned

    @field_validator("class_labels", mode="before")
    @classmethod
    def _normalize_class_labels(cls, value: list[Any]) -> list[str | int | float | bool]:
        return [to_python_scalar(item) for item in value]

    @field_validator("evaluated_at")
    @classmethod
    def _validate_evaluated_at(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "evaluated_at")

    @field_validator("duration_seconds")
    @classmethod
    def _validate_duration(cls, value: float) -> float:
        return validate_finite_float(value, "duration_seconds")

    def to_audit_result_metrics(self) -> dict[str, float]:
        """Return finite computed metrics compatible with Phase 2 ``AuditResult.metrics``."""
        return {key: val for key, val in self.metrics.items() if val is not None}

    def summary(self) -> str:
        """Return a readable summary string for scripts and notebooks."""
        metric_parts = [
            f"{k}={v:.4f}" if v is not None else f"{k}=undefined"
            for k, v in self.metrics.items()
        ]
        metrics_str = ", ".join(metric_parts) if metric_parts else "none"
        return (
            f"EvaluationResult [{self.task_type.value}] | samples={self.sample_count} | "
            f"metrics: {metrics_str} | warnings={len(self.warnings)}"
        )


__all__ = [
    "BinaryCurveData",
    "CalibrationCurveData",
    "ConfusionMatrixResult",
    "EvaluationResult",
    "MetricMetadataEntry",
    "MetricStatus",
    "PredictionSummary",
    "ProbabilityEvaluationSummary",
    "to_python_scalar",
]
