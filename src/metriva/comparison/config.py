"""Configuration contracts for multi-model ranking, business constraints, and comparison."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator, model_validator

from metriva.benchmarking.config import BenchmarkConfig
from metriva.core.enums import TaskType
from metriva.core.models import MetrivaDomainModel
from metriva.core.validation import validate_finite_float
from metriva.generalization.config import GeneralizationConfig
from metriva.robustness.config import RobustnessConfig


class RankingWeights(MetrivaDomainModel):
    """Transparent configurable weights across comparison dimensions.

    Chosen defaults balance predictive quality (0.40) with generalization (0.20),
    robustness (0.15), latency (0.15), and resource efficiency (0.10). Weights are
    dynamically re-normalized across available dimensions so missing dimensions are
    never silently treated as zero scores.
    """

    quality: float = Field(default=0.40, ge=0.0)
    generalization: float = Field(default=0.20, ge=0.0)
    robustness: float = Field(default=0.15, ge=0.0)
    latency: float = Field(default=0.15, ge=0.0)
    resource: float = Field(default=0.10, ge=0.0)
    metric_weights: dict[str, float] = Field(default_factory=dict)

    @field_validator("quality", "generalization", "robustness", "latency", "resource")
    @classmethod
    def _check_weight_finite(cls, value: float) -> float:
        return validate_finite_float(value, "ranking_weight")

    @field_validator("metric_weights")
    @classmethod
    def _check_metric_weights(cls, value: dict[str, float]) -> dict[str, float]:
        cleaned: dict[str, float] = {}
        for key, weight in value.items():
            norm_key = str(key).strip().lower()
            w = validate_finite_float(weight, f"metric_weights[{norm_key}]")
            if w < 0.0:
                raise ValueError(f"Metric weight for '{norm_key}' must be >= 0 (got {w}).")
            cleaned[norm_key] = w
        if cleaned and sum(cleaned.values()) <= 0.0:
            raise ValueError("Sum of non-empty metric_weights must be > 0.")
        return cleaned

    @model_validator(mode="after")
    def _check_positive_sum(self) -> RankingWeights:
        total = self.quality + self.generalization + self.robustness + self.latency + self.resource
        if total <= 0.0:
            raise ValueError("Sum of RankingWeights dimensions must be strictly > 0.")
        return self

    def normalized_dimensions(self) -> dict[str, float]:
        """Return dimension weights normalized to sum to 1.0."""
        raw = {
            "quality": self.quality,
            "generalization": self.generalization,
            "robustness": self.robustness,
            "latency": self.latency,
            "resource": self.resource,
        }
        total = sum(raw.values())
        return {k: float(v / total) for k, v in raw.items()}


class BusinessConstraints(MetrivaDomainModel):
    """Hard deployment/business constraints and explicit user-supplied cost parameters."""

    min_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    min_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    min_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    min_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    min_roc_auc: float | None = Field(default=None, ge=0.0, le=1.0)
    max_mae: float | None = Field(default=None, ge=0.0)
    max_rmse: float | None = Field(default=None, ge=0.0)
    max_mse: float | None = Field(default=None, ge=0.0)
    min_metric_thresholds: dict[str, float] = Field(default_factory=dict)
    max_metric_thresholds: dict[str, float] = Field(default_factory=dict)
    max_latency_ms: float | None = Field(default=None, gt=0.0)
    latency_constraint_stat: Literal[
        "single_mean_ms",
        "single_p95_ms",
        "batch_mean_ms",
        "batch_p95_ms",
    ] = "single_mean_ms"
    max_model_size_mb: float | None = Field(default=None, gt=0.0)
    max_memory_mb: float | None = Field(default=None, gt=0.0)
    min_robustness_score: float | None = Field(default=None, ge=0.0, le=100.0)
    max_generalization_gap: float | None = Field(default=None, ge=0.0)
    disallow_severe_overfitting: bool = False
    cost_matrix: list[list[float]] | None = None
    false_positive_cost: float | None = Field(default=None, ge=0.0)
    false_negative_cost: float | None = Field(default=None, ge=0.0)

    @field_validator("min_metric_thresholds", "max_metric_thresholds")
    @classmethod
    def _check_threshold_dicts(cls, value: dict[str, float]) -> dict[str, float]:
        return {
            str(k).strip().lower(): validate_finite_float(v, f"constraint[{k}]")
            for k, v in value.items()
        }

    @field_validator("cost_matrix")
    @classmethod
    def _check_cost_matrix(cls, value: list[list[float]] | None) -> list[list[float]] | None:
        if value is None:
            return None
        if len(value) == 0 or any(len(row) != len(value) for row in value):
            raise ValueError("cost_matrix must be a non-empty square matrix matching classes.")
        cleaned: list[list[float]] = []
        for r_idx, row in enumerate(value):
            cleaned_row: list[float] = []
            for c_idx, cell in enumerate(row):
                v = validate_finite_float(cell, f"cost_matrix[{r_idx}][{c_idx}]")
                if v < 0.0:
                    raise ValueError("cost_matrix entries must be non-negative.")
                cleaned_row.append(v)
            cleaned.append(cleaned_row)
        return cleaned


class SoftPreferences(MetrivaDomainModel):
    """Bounded soft preferences applied after hard eligibility filtering."""

    prefer_lower_latency: bool = False
    prefer_smaller_memory: bool = False
    prefer_smaller_model_size: bool = False
    prefer_better_generalization: bool = False
    prefer_higher_robustness: bool = False
    prefer_lower_cost: bool = False


class ComparisonConfig(MetrivaDomainModel):
    """Full configuration for automatic multi-model comparison."""

    task_type: TaskType | None = None
    primary_metric: str | None = None
    additional_metrics: list[str] = Field(default_factory=list)
    positive_label: str | int | float | bool | None = None
    run_generalization: bool = True
    run_robustness: bool = True
    run_benchmark: bool = True
    generalization: GeneralizationConfig = Field(default_factory=GeneralizationConfig)
    robustness: RobustnessConfig = Field(default_factory=RobustnessConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    ranking_weights: RankingWeights = Field(default_factory=RankingWeights)
    constraints: BusinessConstraints = Field(default_factory=BusinessConstraints)
    soft_preferences: SoftPreferences = Field(default_factory=SoftPreferences)
    random_seed: int = Field(default=42, ge=0)
    fail_fast: bool = False


__all__ = [
    "BusinessConstraints",
    "ComparisonConfig",
    "RankingWeights",
    "SoftPreferences",
]
