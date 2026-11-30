"""Configuration contracts for the Unified Advanced Model Testing Engine."""

from __future__ import annotations

from pydantic import Field

from metriva.core.constants import DEFAULT_RANDOM_SEED
from metriva.core.models import MetrivaDomainModel
from metriva.data_quality.config import DataQualityConfig
from metriva.drift.config import DriftConfig
from metriva.explainability.config import ExplainabilityConfig
from metriva.robustness.config import PerturbationConfig, RobustnessConfig


class AdvancedTestingConfig(MetrivaDomainModel):
    """Unified configuration coordinating robustness, perturbation, drift, and explainability."""

    run_data_quality: bool = True
    run_robustness: bool = True
    run_perturbation: bool = True
    run_drift: bool = True
    run_explainability: bool = True
    fail_on_subcheck_error: bool = False
    random_seed: int = Field(default=DEFAULT_RANDOM_SEED, ge=0)

    data_quality: DataQualityConfig = Field(default_factory=DataQualityConfig)
    robustness: RobustnessConfig = Field(default_factory=RobustnessConfig)
    perturbation: PerturbationConfig = Field(default_factory=PerturbationConfig)
    drift: DriftConfig = Field(default_factory=DriftConfig)
    explainability: ExplainabilityConfig = Field(default_factory=ExplainabilityConfig)


__all__ = ["AdvancedTestingConfig"]
