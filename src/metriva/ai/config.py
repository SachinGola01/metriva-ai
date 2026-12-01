"""Configuration schemas, enums, and threshold validation for Phase 11."""

from __future__ import annotations

from enum import Enum

from pydantic import Field, field_validator, model_validator

from metriva.core.models import MetrivaDomainModel
from metriva.core.validation import validate_finite_float


class RecommendationPriority(str, Enum):
    """Action prioritization tiers ordered from most urgent to informational."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFORMATIONAL = "informational"


class HealthStatus(str, Enum):
    """Overall and per-dimension model health classification categories."""

    EXCELLENT = "excellent"
    GOOD = "good"
    MODERATE = "moderate"
    POOR = "poor"
    CRITICAL = "critical"
    INCONCLUSIVE = "inconclusive"


class ImplementationDifficulty(str, Enum):
    """Estimated engineering effort required to act on a recommendation."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


class HealthWeights(MetrivaDomainModel):
    """Configurable dimension weights for the 0-100 Model Health Score.

    Default weights sum to 1.0:
    - prediction_quality: 0.25
    - generalization: 0.20
    - data_quality: 0.15
    - robustness: 0.15
    - reliability: 0.15
    - deployment_performance: 0.10
    """

    prediction_quality: float = Field(default=0.25, ge=0.0)
    generalization: float = Field(default=0.20, ge=0.0)
    data_quality: float = Field(default=0.15, ge=0.0)
    robustness: float = Field(default=0.15, ge=0.0)
    reliability: float = Field(default=0.15, ge=0.0)
    deployment_performance: float = Field(default=0.10, ge=0.0)

    @field_validator(
        "prediction_quality",
        "generalization",
        "data_quality",
        "robustness",
        "reliability",
        "deployment_performance",
    )
    @classmethod
    def _check_finite(cls, value: float) -> float:
        return validate_finite_float(value, "health_weight")

    @model_validator(mode="after")
    def _check_positive_sum(self) -> HealthWeights:
        total = (
            self.prediction_quality
            + self.generalization
            + self.data_quality
            + self.robustness
            + self.reliability
            + self.deployment_performance
        )
        if total <= 0.0:
            raise ValueError("Sum of HealthWeights dimensions must be strictly > 0.")
        return self

    def as_dict(self) -> dict[str, float]:
        """Return configured raw weights keyed by canonical dimension name."""
        return {
            "prediction_quality": self.prediction_quality,
            "generalization": self.generalization,
            "data_quality": self.data_quality,
            "robustness": self.robustness,
            "reliability": self.reliability,
            "deployment_performance": self.deployment_performance,
        }

    def normalized(self) -> dict[str, float]:
        """Return dimension weights normalized to sum to 1.0."""
        raw = self.as_dict()
        total = sum(raw.values())
        return {k: float(v / total) for k, v in raw.items()}


class HealthThresholds(MetrivaDomainModel):
    """Score cutoffs and minimum coverage rules for Model Health classification."""

    excellent_min: float = Field(default=85.0, gt=0.0, le=100.0)
    good_min: float = Field(default=70.0, gt=0.0, le=100.0)
    moderate_min: float = Field(default=50.0, gt=0.0, le=100.0)
    poor_min: float = Field(default=30.0, ge=0.0, le=100.0)
    min_dimensions_for_score: int = Field(default=2, ge=1, le=6)
    min_coverage_for_score: float = Field(default=0.20, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_monotonic_cutoffs(self) -> HealthThresholds:
        if not (self.poor_min < self.moderate_min < self.good_min < self.excellent_min):
            raise ValueError(
                "HealthThresholds must satisfy poor_min < moderate_min < good_min < excellent_min."
            )
        return self


class AdvisorThresholds(MetrivaDomainModel):
    """Evidence-backed diagnostic thresholds for rule-based issue detection."""

    min_classification_accuracy: float = Field(default=0.70, ge=0.0, le=1.0)
    critical_classification_accuracy: float = Field(default=0.55, ge=0.0, le=1.0)
    min_precision: float = Field(default=0.65, ge=0.0, le=1.0)
    min_recall: float = Field(default=0.65, ge=0.0, le=1.0)
    min_f1: float = Field(default=0.65, ge=0.0, le=1.0)
    min_roc_auc: float = Field(default=0.70, ge=0.0, le=1.0)
    per_class_recall_gap: float = Field(default=0.30, ge=0.0, le=1.0)
    min_r2: float = Field(default=0.50, le=1.0)
    critical_r2: float = Field(default=0.15, le=1.0)
    max_mape: float = Field(default=0.25, gt=0.0)
    max_missing_pct: float = Field(default=0.05, ge=0.0, le=1.0)
    critical_missing_pct: float = Field(default=0.25, ge=0.0, le=1.0)
    max_duplicate_pct: float = Field(default=0.02, ge=0.0, le=1.0)
    min_robustness_score: float = Field(default=70.0, ge=0.0, le=100.0)
    critical_robustness_score: float = Field(default=45.0, ge=0.0, le=100.0)
    max_label_flip_rate: float = Field(default=0.15, ge=0.0, le=1.0)
    max_drift_severity_score: float = Field(default=35.0, ge=0.0, le=100.0)
    dominant_feature_share: float = Field(default=0.60, gt=0.0, le=1.0)
    max_latency_ms: float = Field(default=100.0, gt=0.0)
    critical_latency_ms: float = Field(default=500.0, gt=0.0)
    min_throughput_sps: float = Field(default=20.0, gt=0.0)
    max_artifact_size_mb: float = Field(default=100.0, gt=0.0)
    max_memory_mb: float = Field(default=1024.0, gt=0.0)


class AdvisorConfig(MetrivaDomainModel):
    """Configuration controlling rule-based issue detection and recommendation generation."""

    thresholds: AdvisorThresholds = Field(default_factory=AdvisorThresholds)
    min_priority: RecommendationPriority | None = None
    max_recommendations: int = Field(default=25, ge=1, le=200)
    include_informational: bool = True
    use_optional_provider: bool = False


class HealthScoreConfig(MetrivaDomainModel):
    """Configuration controlling multi-dimension Model Health Score computation."""

    weights: HealthWeights = Field(default_factory=HealthWeights)
    thresholds: HealthThresholds = Field(default_factory=HealthThresholds)
    deployment_latency_target_ms: float = Field(default=100.0, gt=0.0)
    deployment_size_target_mb: float = Field(default=100.0, gt=0.0)
    deployment_memory_target_mb: float = Field(default=1024.0, gt=0.0)


__all__ = [
    "AdvisorConfig",
    "AdvisorThresholds",
    "HealthScoreConfig",
    "HealthStatus",
    "HealthThresholds",
    "HealthWeights",
    "ImplementationDifficulty",
    "RecommendationPriority",
]
