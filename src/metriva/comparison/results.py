"""Structured JSON-safe Pydantic v2 result contracts for model comparison."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import Field, field_validator

from metriva.benchmarking.results import ModelBenchmarkResult
from metriva.comparison.config import RankingWeights
from metriva.core.enums import TaskType
from metriva.core.models import MetrivaDomainModel
from metriva.core.validation import validate_finite_float, validate_timezone_aware
from metriva.evaluation.results import EvaluationResult
from metriva.generalization.results import GeneralizationResult
from metriva.robustness.results import RobustnessResult


def _opt_finite(value: float | None, field_name: str) -> float | None:
    if value is None:
        return None
    return validate_finite_float(value, field_name)


class ModelExecutionStatus(str, Enum):
    """Per-model execution state inside a multi-model comparison."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    INCOMPATIBLE = "incompatible"


class ModelCandidateRecord(MetrivaDomainModel):
    """Complete evaluation, generalization, robustness, and benchmark record for one model."""

    model_name: str
    framework: str
    task_type: TaskType | None = None
    status: ModelExecutionStatus
    failure_reason: str | None = None
    evaluation: EvaluationResult | None = None
    generalization: GeneralizationResult | None = None
    robustness: RobustnessResult | None = None
    benchmark: ModelBenchmarkResult | None = None
    expected_misclassification_cost: float | None = None
    unsupported_capabilities: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @field_validator("expected_misclassification_cost")
    @classmethod
    def _check_cost(cls, value: float | None) -> float | None:
        return _opt_finite(value, "expected_misclassification_cost")


class MetricComparisonEntry(MetrivaDomainModel):
    """Cross-model metric comparison row for one metric ID."""

    metric_id: str
    display_name: str
    optimization_direction: str
    values: dict[str, float | None] = Field(default_factory=dict)
    best_model: str | None = None
    best_models_tied: list[str] = Field(default_factory=list)
    best_value: float | None = None
    unavailable_models: dict[str, str] = Field(default_factory=dict)

    @field_validator("best_value")
    @classmethod
    def _check_best_val(cls, value: float | None) -> float | None:
        return _opt_finite(value, "best_value")


class DimensionScoreBreakdown(MetrivaDomainModel):
    """Transparent per-dimension score and weight contribution for one model."""

    dimension: str
    available: bool
    raw_value: float | None = None
    normalized_score: float | None = Field(default=None, ge=0.0, le=1.0)
    configured_weight: float = Field(ge=0.0)
    effective_weight: float = Field(ge=0.0)
    weighted_contribution: float | None = Field(default=None, ge=0.0, le=1.0)
    explanation: str

    @field_validator(
        "raw_value",
        "normalized_score",
        "configured_weight",
        "effective_weight",
        "weighted_contribution",
    )
    @classmethod
    def _check_dim_floats(cls, value: float | None) -> float | None:
        return _opt_finite(value, "dimension_score")


class ConstraintCheckItem(MetrivaDomainModel):
    """Outcome of a single hard business/deployment constraint check."""

    constraint_name: str
    passed: bool
    required_threshold: str
    observed_value: float | str | None = None
    violation_reason: str | None = None


class ModelConstraintEvaluation(MetrivaDomainModel):
    """Complete hard constraint evaluation summary for a single candidate model."""

    model_name: str
    eligible: bool
    checks: list[ConstraintCheckItem] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)


class RankedModelEntry(MetrivaDomainModel):
    """Final rank entry combining eligibility, score breakdown, and ranking explanation."""

    rank: int = Field(ge=1)
    eligible: bool
    eligible_rank: int | None = Field(default=None, ge=1)
    model_name: str
    overall_score: float | None = Field(default=None, ge=0.0, le=100.0)
    dimension_scores: dict[str, DimensionScoreBreakdown] = Field(default_factory=dict)
    available_dimensions: list[str] = Field(default_factory=list)
    missing_dimensions: list[str] = Field(default_factory=list)
    soft_bonus: float = 0.0
    primary_metric_value: float | None = None
    constraint_evaluation: ModelConstraintEvaluation
    rank_explanation: str
    tie_breaker_used: str | None = None

    @field_validator("overall_score", "soft_bonus", "primary_metric_value")
    @classmethod
    def _check_rank_floats(cls, value: float | None) -> float | None:
        return _opt_finite(value, "ranking_value")


class WinnerRecommendation(MetrivaDomainModel):
    """Deterministic, evidence-grounded winner recommendation and trade-off analysis."""

    status: Literal["recommended", "no_eligible_winner", "inconclusive"]
    overall_winner: str | None = None
    best_predictive_model: str | None = None
    best_generalizing_model: str | None = None
    most_robust_model: str | None = None
    fastest_model: str | None = None
    smallest_model: str | None = None
    lowest_memory_model: str | None = None
    lowest_cost_model: str | None = None
    best_constrained_model: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)
    tradeoffs: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @field_validator("confidence")
    @classmethod
    def _check_conf(cls, value: float) -> float:
        return validate_finite_float(value, "confidence")


class ModelComparisonResult(MetrivaDomainModel):
    """Complete Phase 10 Automatic Model Comparison result contract."""

    comparison_id: str = Field(default_factory=lambda: str(uuid4()))
    task_type: TaskType
    primary_metric: str
    metrics_evaluated: list[str] = Field(default_factory=list)
    model_names: list[str] = Field(default_factory=list)
    models: dict[str, ModelCandidateRecord] = Field(default_factory=dict)
    metric_table: list[MetricComparisonEntry] = Field(default_factory=list)
    ranking_weights: RankingWeights
    effective_weights: dict[str, float] = Field(default_factory=dict)
    ranking_mode: str = "multi_dimension"
    ranking: list[RankedModelEntry] = Field(default_factory=list)
    constraint_results: dict[str, ModelConstraintEvaluation] = Field(default_factory=dict)
    recommendation: WinnerRecommendation
    warnings: list[str] = Field(default_factory=list)
    unsupported_capabilities: dict[str, list[str]] = Field(default_factory=dict)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    compared_at: datetime

    @field_validator("duration_seconds")
    @classmethod
    def _check_dur(cls, value: float) -> float:
        return validate_finite_float(value, "duration_seconds")

    @field_validator("compared_at")
    @classmethod
    def _check_ts(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "compared_at")

    def summary(self) -> str:
        """Return a concise deterministic human-readable comparison summary."""
        winner_str = self.recommendation.overall_winner or "none"
        lines = [
            f"ModelComparisonResult [{self.task_type.value}] | "
            f"models={len(self.model_names)} | mode={self.ranking_mode} | "
            f"status={self.recommendation.status} | winner={winner_str}"
        ]
        for entry in self.ranking:
            score_str = f"{entry.overall_score:.2f}" if entry.overall_score is not None else "n/a"
            elig_str = "eligible" if entry.eligible else "INELIGIBLE"
            lines.append(
                f"  #{entry.rank} {entry.model_name} ({elig_str}): "
                f"score={score_str} | {self.primary_metric}={entry.primary_metric_value}"
            )
        return "\n".join(lines)


__all__ = [
    "ConstraintCheckItem",
    "DimensionScoreBreakdown",
    "MetricComparisonEntry",
    "ModelCandidateRecord",
    "ModelComparisonResult",
    "ModelConstraintEvaluation",
    "ModelExecutionStatus",
    "RankedModelEntry",
    "WinnerRecommendation",
]
