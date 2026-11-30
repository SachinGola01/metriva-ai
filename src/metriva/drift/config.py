"""Configuration contracts for MetrivaAI Drift Detection Engine."""

from __future__ import annotations

from enum import Enum

from pydantic import Field, model_validator

from metriva.core.constants import DEFAULT_RANDOM_SEED
from metriva.core.models import MetrivaDomainModel


class MultipleComparisonMethod(str, Enum):
    """Supported multiple-hypothesis p-value adjustment methods."""

    NONE = "none"
    BONFERRONI = "bonferroni"
    BENJAMINI_HOCHBERG = "benjamini_hochberg"


class DriftThresholds(MetrivaDomainModel):
    """Configurable statistical and divergence thresholds for drift detection."""

    psi_moderate: float = Field(default=0.10, gt=0.0)
    psi_severe: float = Field(default=0.25, gt=0.0)
    js_moderate: float = Field(default=0.10, gt=0.0, le=1.0)
    js_severe: float = Field(default=0.25, gt=0.0, le=1.0)
    significance_level: float = Field(default=0.05, gt=0.0, lt=1.0)
    missing_rate_delta_threshold: float = Field(default=0.05, gt=0.0, le=1.0)
    concept_degradation_pct_threshold: float = Field(default=0.05, gt=0.0, le=1.0)
    relationship_shift_threshold: float = Field(default=0.20, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_threshold_order(self) -> DriftThresholds:
        if self.psi_moderate > self.psi_severe:
            raise ValueError("psi_moderate must be <= psi_severe.")
        if self.js_moderate > self.js_severe:
            raise ValueError("js_moderate must be <= js_severe.")
        return self


class DriftConfig(MetrivaDomainModel):
    """Configuration controlling data, prediction, and concept drift detection."""

    thresholds: DriftThresholds = Field(default_factory=DriftThresholds)
    psi_bins: int = Field(default=10, ge=2, le=50)
    psi_epsilon: float = Field(default=1e-6, gt=0.0, lt=0.1)
    min_sample_size: int = Field(default=30, ge=2)
    multiple_comparison: MultipleComparisonMethod = MultipleComparisonMethod.BENJAMINI_HOCHBERG
    drift_share_alert_threshold: float = Field(default=0.30, gt=0.0, le=1.0)
    random_seed: int = Field(default=DEFAULT_RANDOM_SEED, ge=0)


__all__ = [
    "DriftConfig",
    "DriftThresholds",
    "MultipleComparisonMethod",
]
