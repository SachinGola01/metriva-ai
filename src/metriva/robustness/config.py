"""Configuration models for MetrivaAI perturbation analysis and robustness testing."""

from __future__ import annotations

from enum import Enum

from pydantic import Field, model_validator

from metriva.core.constants import DEFAULT_RANDOM_SEED
from metriva.core.models import MetrivaDomainModel


class PerturbationStrategy(str, Enum):
    """Supported controlled input perturbation strategies."""

    GAUSSIAN_NOISE = "gaussian_noise"
    SMALL_VARIATION = "small_variation"
    FEATURE_MASKING = "feature_masking"
    MISSING_VALUE = "missing_value"
    SCALING_VARIATION = "scaling_variation"
    CATEGORICAL_SWAP = "categorical_swap"
    DISTRIBUTION_SHIFT = "distribution_shift"


class PerturbationConfig(MetrivaDomainModel):
    """Configuration controlling perturbation experiments and sensitivity stats."""

    strategies: list[PerturbationStrategy] = Field(
        default_factory=lambda: [
            PerturbationStrategy.GAUSSIAN_NOISE,
            PerturbationStrategy.SMALL_VARIATION,
            PerturbationStrategy.FEATURE_MASKING,
            PerturbationStrategy.SCALING_VARIATION,
            PerturbationStrategy.CATEGORICAL_SWAP,
        ]
    )
    intensity: float = Field(default=0.10, gt=0.0, le=5.0)
    sample_size: int | None = Field(default=None, ge=1)
    random_seed: int = Field(default=DEFAULT_RANDOM_SEED, ge=0)
    features: list[str] | None = None
    per_feature: bool = True
    probability_flip_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    regression_relative_tolerance: float = Field(default=0.10, gt=0.0)
    max_stored_predictions: int = Field(default=500, ge=10, le=10000)

    @model_validator(mode="after")
    def _validate_strategies(self) -> PerturbationConfig:
        if not self.strategies:
            raise ValueError("At least one perturbation strategy must be configured.")
        return self


class RobustnessScoreWeights(MetrivaDomainModel):
    """Transparent component weights for the 0-100 RobustnessScoreBreakdown."""

    performance_retention: float = Field(default=0.50, ge=0.0)
    prediction_consistency: float = Field(default=0.35, ge=0.0)
    probability_stability: float = Field(default=0.15, ge=0.0)

    @model_validator(mode="after")
    def _validate_positive_total(self) -> RobustnessScoreWeights:
        total = (
            self.performance_retention
            + self.prediction_consistency
            + self.probability_stability
        )
        if total <= 0.0:
            raise ValueError("At least one RobustnessScoreWeights component must be > 0.")
        return self


class RobustnessConfig(MetrivaDomainModel):
    """Configuration controlling end-to-end model robustness testing."""

    perturbation: PerturbationConfig = Field(default_factory=PerturbationConfig)
    scenarios: list[PerturbationStrategy] = Field(
        default_factory=lambda: [
            PerturbationStrategy.GAUSSIAN_NOISE,
            PerturbationStrategy.SMALL_VARIATION,
            PerturbationStrategy.FEATURE_MASKING,
            PerturbationStrategy.MISSING_VALUE,
            PerturbationStrategy.SCALING_VARIATION,
            PerturbationStrategy.CATEGORICAL_SWAP,
            PerturbationStrategy.DISTRIBUTION_SHIFT,
        ]
    )
    intensities: list[float] = Field(default_factory=lambda: [0.05, 0.15])
    sample_size: int | None = Field(default=None, ge=1)
    random_seed: int = Field(default=DEFAULT_RANDOM_SEED, ge=0)
    features: list[str] | None = None
    high_sensitivity_flip_threshold: float = Field(default=0.15, gt=0.0, le=1.0)
    max_acceptable_degradation_pct: float = Field(default=0.15, gt=0.0, le=1.0)
    weights: RobustnessScoreWeights = Field(default_factory=RobustnessScoreWeights)

    @model_validator(mode="after")
    def _validate_scenarios_and_intensities(self) -> RobustnessConfig:
        if not self.scenarios:
            raise ValueError("At least one robustness scenario must be configured.")
        if not self.intensities:
            raise ValueError("At least one robustness intensity value must be provided.")
        for item in self.intensities:
            if item <= 0.0 or item > 5.0:
                raise ValueError(
                    f"Robustness intensity must be in (0.0, 5.0], got {item!r}."
                )
        return self


__all__ = [
    "PerturbationConfig",
    "PerturbationStrategy",
    "RobustnessConfig",
    "RobustnessScoreWeights",
]
