"""Structured JSON-safe contracts for the Unified Advanced Model Testing Engine."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import Field, field_validator

from metriva.core.models import (
    DatasetMetadata,
    EvaluationConfig,
    MetrivaDomainModel,
    ModelMetadata,
    Recommendation,
)
from metriva.core.validation import validate_finite_float, validate_timezone_aware
from metriva.data_quality.results import DataQualityResult
from metriva.drift.results import DriftResult
from metriva.evaluation.results import EvaluationResult
from metriva.explainability.results import ExplainabilityResult
from metriva.robustness.results import (
    ModelTestFinding,
    PerturbationAnalysisReport,
    RobustnessResult,
)


def _opt_finite(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    return validate_finite_float(value, name)


class CheckStatus(str, Enum):
    """Execution status of each individual testing sub-component."""

    COMPLETED = "completed"
    SKIPPED = "skipped"
    UNSUPPORTED = "unsupported"
    FAILED = "failed"


class AdvancedTestingScores(MetrivaDomainModel):
    """Transparent multi-dimensional summary scores (without inventing a single magic score)."""

    robustness_score: float | None = Field(default=None, ge=0.0, le=100.0)
    prediction_stability_score: float | None = Field(default=None, ge=0.0, le=100.0)
    data_drift_severity_score: float | None = Field(default=None, ge=0.0, le=100.0)
    drift_stability_score: float | None = Field(default=None, ge=0.0, le=100.0)
    mean_performance_degradation_pct: float | None = Field(default=None, ge=0.0)
    worst_performance_degradation_pct: float | None = Field(default=None, ge=0.0)
    data_quality_score: float | None = Field(default=None, ge=0.0, le=100.0)
    scoring_notes: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @field_validator(
        "robustness_score",
        "prediction_stability_score",
        "data_drift_severity_score",
        "drift_stability_score",
        "mean_performance_degradation_pct",
        "worst_performance_degradation_pct",
        "data_quality_score",
    )
    @classmethod
    def _check_opt(cls, value: float | None) -> float | None:
        return _opt_finite(value, "advanced_testing_score")


class AdvancedTestingResult(MetrivaDomainModel):
    """Unified, JSON-safe Pydantic v2 result payload shared across CLI, SDK, and Web."""

    testing_id: str = Field(default_factory=lambda: str(uuid4()))
    model_metadata: ModelMetadata
    dataset_metadata: DatasetMetadata | None = None
    reference_dataset_metadata: DatasetMetadata | None = None
    evaluation_config: EvaluationConfig | None = None
    config: dict[str, Any] = Field(default_factory=dict)

    data_quality_result: DataQualityResult | None = None
    baseline_evaluation: EvaluationResult | None = None
    robustness_result: RobustnessResult | None = None
    perturbation_report: PerturbationAnalysisReport | None = None
    drift_result: DriftResult | None = None
    explainability_result: ExplainabilityResult | None = None

    scores: AdvancedTestingScores
    findings: list[ModelTestFinding] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    check_statuses: dict[str, CheckStatus] = Field(default_factory=dict)
    skipped_checks: dict[str, str] = Field(default_factory=dict)
    unsupported_checks: dict[str, str] = Field(default_factory=dict)
    failed_checks: dict[str, str] = Field(default_factory=dict)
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
        return (
            f"AdvancedTestingResult | model={self.model_metadata.model_name} | "
            f"robustness={self.scores.robustness_score} | "
            f"stability={self.scores.prediction_stability_score} | "
            f"drift_severity={self.scores.data_drift_severity_score} | "
            f"findings={len(self.findings)}"
        )


__all__ = [
    "AdvancedTestingResult",
    "AdvancedTestingScores",
    "CheckStatus",
]
