"""Configuration contracts for MetrivaAI Model Explainability Engine."""

from __future__ import annotations

from enum import Enum

from pydantic import Field

from metriva.core.constants import DEFAULT_RANDOM_SEED
from metriva.core.models import MetrivaDomainModel


class ExplainabilityMethod(str, Enum):
    """Supported explanation methods."""

    PERMUTATION_IMPORTANCE = "permutation_importance"
    PERTURBATION_SENSITIVITY = "perturbation_sensitivity"
    MODEL_NATIVE_ATTRIBUTES = "model_native_attributes"
    LOCAL_OCCLUSION = "local_occlusion"
    SHAP = "shap"


class ExplainabilityConfig(MetrivaDomainModel):
    """Configuration controlling global and local model explanations."""

    sample_size: int = Field(default=200, ge=2)
    n_repeats: int = Field(default=5, ge=1, le=50)
    local_instance_indices: list[int] = Field(default_factory=lambda: [0, 1, 2])
    random_seed: int = Field(default=DEFAULT_RANDOM_SEED, ge=0)
    use_shap_if_available: bool = False
    max_shap_samples: int = Field(default=100, ge=2, le=1000)


__all__ = [
    "ExplainabilityConfig",
    "ExplainabilityMethod",
]
