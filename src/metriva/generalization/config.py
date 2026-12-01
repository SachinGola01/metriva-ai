"""Configuration models and per-metric threshold profiles for Generalization Analysis."""

from __future__ import annotations

from enum import Enum

from pydantic import Field, model_validator

from metriva.core.constants import DEFAULT_RANDOM_SEED
from metriva.core.enums import TaskType
from metriva.core.models import MetrivaDomainModel
from metriva.core.validation import validate_finite_float


class GeneralizationDiagnosis(str, Enum):
    """Automatic classification of a model's generalization behavior."""

    OVERFITTING = "overfitting"
    UNDERFITTING = "underfitting"
    GOOD_GENERALIZATION = "good_generalization"
    HIGH_VARIANCE = "high_variance"
    INCONCLUSIVE = "inconclusive"


class EvidenceStrength(str, Enum):
    """Confidence or evidence strength supporting a diagnosis or possible cause."""

    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"


class MetricGapThresholds(MetrivaDomainModel):
    """Configurable per-metric thresholds for gap and fit quality interpretation.

    Avoids applying one universal threshold blindly across accuracy, AUC, R2, and
    scale-dependent error metrics such as RMSE or MAE.
    """

    acceptable_gap: float | None = Field(default=None, gt=0.0)
    significant_gap: float | None = Field(default=None, gt=0.0)
    acceptable_relative_gap: float | None = Field(default=None, gt=0.0, le=1.0)
    significant_relative_gap: float | None = Field(default=None, gt=0.0, le=1.0)
    strong_train_threshold: float | None = None
    poor_performance_threshold: float | None = None
    is_scale_dependent_error: bool = False

    @model_validator(mode="after")
    def _validate_consistency(self) -> MetricGapThresholds:
        for attr in (
            "acceptable_gap",
            "significant_gap",
            "acceptable_relative_gap",
            "significant_relative_gap",
            "strong_train_threshold",
            "poor_performance_threshold",
        ):
            val = getattr(self, attr)
            if val is not None:
                validate_finite_float(val, f"MetricGapThresholds.{attr}")
        if (
            self.acceptable_gap is not None
            and self.significant_gap is not None
            and self.acceptable_gap > self.significant_gap
        ):
            raise ValueError("acceptable_gap cannot exceed significant_gap.")
        if (
            self.acceptable_relative_gap is not None
            and self.significant_relative_gap is not None
            and self.acceptable_relative_gap > self.significant_relative_gap
        ):
            raise ValueError("acceptable_relative_gap cannot exceed significant_relative_gap.")
        return self


DEFAULT_METRIC_THRESHOLD_PROFILES: dict[str, MetricGapThresholds] = {
    "accuracy": MetricGapThresholds(
        acceptable_gap=0.04,
        significant_gap=0.08,
        acceptable_relative_gap=0.05,
        significant_relative_gap=0.10,
        strong_train_threshold=0.82,
        poor_performance_threshold=0.65,
    ),
    "balanced_accuracy": MetricGapThresholds(
        acceptable_gap=0.05,
        significant_gap=0.09,
        acceptable_relative_gap=0.06,
        significant_relative_gap=0.11,
        strong_train_threshold=0.80,
        poor_performance_threshold=0.60,
    ),
    "precision": MetricGapThresholds(
        acceptable_gap=0.05,
        significant_gap=0.10,
        acceptable_relative_gap=0.06,
        significant_relative_gap=0.12,
        strong_train_threshold=0.80,
        poor_performance_threshold=0.60,
    ),
    "precision_macro": MetricGapThresholds(
        acceptable_gap=0.05,
        significant_gap=0.10,
        acceptable_relative_gap=0.06,
        significant_relative_gap=0.12,
        strong_train_threshold=0.80,
        poor_performance_threshold=0.60,
    ),
    "recall": MetricGapThresholds(
        acceptable_gap=0.05,
        significant_gap=0.10,
        acceptable_relative_gap=0.06,
        significant_relative_gap=0.12,
        strong_train_threshold=0.80,
        poor_performance_threshold=0.60,
    ),
    "recall_macro": MetricGapThresholds(
        acceptable_gap=0.05,
        significant_gap=0.10,
        acceptable_relative_gap=0.06,
        significant_relative_gap=0.12,
        strong_train_threshold=0.80,
        poor_performance_threshold=0.60,
    ),
    "f1": MetricGapThresholds(
        acceptable_gap=0.05,
        significant_gap=0.10,
        acceptable_relative_gap=0.06,
        significant_relative_gap=0.12,
        strong_train_threshold=0.80,
        poor_performance_threshold=0.60,
    ),
    "f1_macro": MetricGapThresholds(
        acceptable_gap=0.05,
        significant_gap=0.10,
        acceptable_relative_gap=0.06,
        significant_relative_gap=0.12,
        strong_train_threshold=0.80,
        poor_performance_threshold=0.60,
    ),
    "f1_weighted": MetricGapThresholds(
        acceptable_gap=0.05,
        significant_gap=0.10,
        acceptable_relative_gap=0.06,
        significant_relative_gap=0.12,
        strong_train_threshold=0.80,
        poor_performance_threshold=0.60,
    ),
    "roc_auc": MetricGapThresholds(
        acceptable_gap=0.04,
        significant_gap=0.08,
        acceptable_relative_gap=0.05,
        significant_relative_gap=0.10,
        strong_train_threshold=0.82,
        poor_performance_threshold=0.62,
    ),
    "r2": MetricGapThresholds(
        acceptable_gap=0.06,
        significant_gap=0.12,
        acceptable_relative_gap=0.10,
        significant_relative_gap=0.20,
        strong_train_threshold=0.72,
        poor_performance_threshold=0.35,
    ),
    "explained_variance": MetricGapThresholds(
        acceptable_gap=0.06,
        significant_gap=0.12,
        acceptable_relative_gap=0.10,
        significant_relative_gap=0.20,
        strong_train_threshold=0.72,
        poor_performance_threshold=0.35,
    ),
    "rmse": MetricGapThresholds(
        acceptable_relative_gap=0.15,
        significant_relative_gap=0.30,
        is_scale_dependent_error=True,
    ),
    "mse": MetricGapThresholds(
        acceptable_relative_gap=0.25,
        significant_relative_gap=0.50,
        is_scale_dependent_error=True,
    ),
    "mae": MetricGapThresholds(
        acceptable_relative_gap=0.15,
        significant_relative_gap=0.30,
        is_scale_dependent_error=True,
    ),
    "log_loss": MetricGapThresholds(
        acceptable_gap=0.08,
        significant_gap=0.18,
        acceptable_relative_gap=0.15,
        significant_relative_gap=0.30,
        strong_train_threshold=0.35,
        poor_performance_threshold=0.65,
    ),
    "brier_score": MetricGapThresholds(
        acceptable_gap=0.03,
        significant_gap=0.07,
        acceptable_relative_gap=0.15,
        significant_relative_gap=0.30,
        strong_train_threshold=0.15,
        poor_performance_threshold=0.24,
    ),
}


class LearningCurveConfig(MetrivaDomainModel):
    """Configuration controlling deterministic learning-curve subset evaluation."""

    enabled: bool = True
    train_sizes: list[float] = Field(default_factory=lambda: [0.2, 0.4, 0.6, 0.8, 1.0])
    n_splits: int = Field(default=3, ge=2, le=20)
    min_samples_per_subset: int = Field(default=8, ge=2)
    random_seed: int = Field(default=DEFAULT_RANDOM_SEED, ge=0)
    stratify_classification: bool = True
    shuffle: bool = True

    @model_validator(mode="after")
    def _validate_train_sizes(self) -> LearningCurveConfig:
        if not self.train_sizes:
            raise ValueError("LearningCurveConfig.train_sizes must not be empty.")
        validated: list[float] = []
        for size in self.train_sizes:
            val = validate_finite_float(size, "LearningCurveConfig.train_sizes")
            if val <= 0.0 or val > 1.0:
                raise ValueError(
                    f"Each fractional train_size must be in (0.0, 1.0], got {val}."
                )
            validated.append(val)
        if sorted(set(validated)) != validated:
            raise ValueError(
                "LearningCurveConfig.train_sizes must be strictly increasing without duplicates."
            )
        return self


class GeneralizationConfig(MetrivaDomainModel):
    """Top-level configuration controlling Overfitting & Underfitting Detection."""

    task_type: TaskType | None = None
    primary_metric: str | None = None
    additional_metrics: list[str] = Field(default_factory=list)
    learning_curve: LearningCurveConfig = Field(default_factory=LearningCurveConfig)
    random_seed: int = Field(default=DEFAULT_RANDOM_SEED, ge=0)
    metric_thresholds: dict[str, MetricGapThresholds] = Field(default_factory=dict)
    gap_threshold: float | None = Field(default=None, gt=0.0)
    relative_gap_threshold: float | None = Field(default=None, gt=0.0, le=1.0)
    strong_train_score_threshold: float | None = None
    poor_performance_threshold: float | None = None
    high_variance_std_threshold: float = Field(default=0.05, gt=0.0)
    high_variance_relative_std_threshold: float = Field(default=0.15, gt=0.0)
    min_samples_for_diagnosis: int = Field(default=10, ge=2)
    check_train_test_overlap: bool = True
    evaluation_options: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_fields(self) -> GeneralizationConfig:
        for attr in (
            "gap_threshold",
            "relative_gap_threshold",
            "strong_train_score_threshold",
            "poor_performance_threshold",
            "high_variance_std_threshold",
            "high_variance_relative_std_threshold",
        ):
            val = getattr(self, attr)
            if val is not None:
                validate_finite_float(val, f"GeneralizationConfig.{attr}")
        return self


__all__ = [
    "DEFAULT_METRIC_THRESHOLD_PROFILES",
    "EvidenceStrength",
    "GeneralizationConfig",
    "GeneralizationDiagnosis",
    "LearningCurveConfig",
    "MetricGapThresholds",
]
