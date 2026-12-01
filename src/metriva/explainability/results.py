"""Structured JSON-safe Pydantic v2 result contracts for Explainability."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import Field, field_validator

from metriva.core.models import (
    DatasetMetadata,
    MetrivaDomainModel,
    ModelMetadata,
    Recommendation,
)
from metriva.core.validation import validate_finite_float, validate_timezone_aware
from metriva.evaluation.results import to_python_scalar
from metriva.explainability.config import ExplainabilityConfig
from metriva.robustness.results import ModelTestFinding


class ExplanationOrigin(str, Enum):
    """Distinguishes model-agnostic, model-specific, approximate, and unsupported explanations."""

    MODEL_AGNOSTIC = "model_agnostic"
    MODEL_SPECIFIC = "model_specific"
    APPROXIMATE = "approximate"
    UNSUPPORTED = "unsupported"


class FeatureImportanceEntry(MetrivaDomainModel):
    """Ranked importance score for one feature."""

    feature: str
    importance: float
    std: float | None = Field(default=None, ge=0.0)
    rank: int = Field(ge=1)
    origin: ExplanationOrigin
    method: str

    @field_validator("importance")
    @classmethod
    def _check_imp(cls, value: float) -> float:
        return validate_finite_float(value, "importance")

    @field_validator("std")
    @classmethod
    def _check_std(cls, value: float | None) -> float | None:
        if value is None:
            return None
        return validate_finite_float(value, "std")


class LocalFeatureContribution(MetrivaDomainModel):
    """Per-feature contribution estimate for a single prediction instance."""

    feature: str
    feature_value: Any
    baseline_value: Any
    contribution: float
    abs_contribution: float = Field(ge=0.0)
    origin: ExplanationOrigin

    @field_validator("feature_value", "baseline_value", mode="before")
    @classmethod
    def _sanitize_scalars(cls, value: Any) -> Any:
        if value is None:
            return None
        return to_python_scalar(value)

    @field_validator("contribution", "abs_contribution")
    @classmethod
    def _check_contrib(cls, value: float) -> float:
        return validate_finite_float(value, "contribution")


class LocalExplanationResult(MetrivaDomainModel):
    """Local prediction explanation for one sample instance."""

    sample_index: int = Field(ge=0)
    predicted_value: Any
    predicted_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    base_value: float | None = None
    method: str
    origin: ExplanationOrigin
    contributions: list[LocalFeatureContribution] = Field(default_factory=list)
    summary: str

    @field_validator("predicted_value", mode="before")
    @classmethod
    def _check_pred_val(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [to_python_scalar(v) for v in value]
        return to_python_scalar(value)

    @field_validator("predicted_probability", "base_value")
    @classmethod
    def _check_opt_float(cls, value: float | None) -> float | None:
        if value is None:
            return None
        return validate_finite_float(value, "local_explanation_scalar")


class ExplainabilityCapabilityReport(MetrivaDomainModel):
    """Transparent report of supported, approximate, and unsupported explainability methods."""

    native_feature_importance_supported: bool | None = None
    shap_requested: bool = False
    shap_available: bool = False
    methods_executed: list[str] = Field(default_factory=list)
    method_origins: dict[str, ExplanationOrigin] = Field(default_factory=dict)
    unsupported_methods: dict[str, str] = Field(default_factory=dict)


class ExplainabilityResult(MetrivaDomainModel):
    """Complete JSON-safe output contract from ExplainabilityEngine."""

    explanation_id: str = Field(default_factory=lambda: str(uuid4()))
    model_metadata: ModelMetadata
    dataset_metadata: DatasetMetadata | None = None
    config: ExplainabilityConfig
    feature_names: list[str] = Field(default_factory=list)
    sample_count: int = Field(ge=0)
    global_importances: list[FeatureImportanceEntry] = Field(default_factory=list)
    native_importances: list[FeatureImportanceEntry] = Field(default_factory=list)
    sensitivity_importances: list[FeatureImportanceEntry] = Field(default_factory=list)
    local_explanations: list[LocalExplanationResult] = Field(default_factory=list)
    capability_report: ExplainabilityCapabilityReport
    behavior_summary: str
    findings: list[ModelTestFinding] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    explained_at: datetime

    @field_validator("duration_seconds")
    @classmethod
    def _check_dur(cls, value: float) -> float:
        return validate_finite_float(value, "duration_seconds")

    @field_validator("explained_at")
    @classmethod
    def _check_ts(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "explained_at")

    def summary(self) -> str:
        """Return a readable summary string for scripts and notebooks."""
        top = [e.feature for e in self.global_importances[:3]]
        return (
            f"ExplainabilityResult | samples={self.sample_count} | "
            f"methods={self.capability_report.methods_executed} | top_features={top}"
        )


__all__ = [
    "ExplainabilityCapabilityReport",
    "ExplainabilityResult",
    "ExplanationOrigin",
    "FeatureImportanceEntry",
    "LocalExplanationResult",
    "LocalFeatureContribution",
]
