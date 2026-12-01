"""Structured JSON-safe Pydantic v2 result contracts for Improvement Advisor & Health Score."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import Field, field_validator

from metriva.ai.config import (
    HealthStatus,
    HealthWeights,
    ImplementationDifficulty,
    RecommendationPriority,
)
from metriva.core.enums import SeverityLevel
from metriva.core.models import MetrivaDomainModel
from metriva.core.validation import validate_finite_float, validate_timezone_aware
from metriva.generalization.config import EvidenceStrength


def _opt_finite(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    return validate_finite_float(value, name)


class IssueCategory(str, Enum):
    """Diagnostic issue domain categories across MetrivaAI engines."""

    PREDICTION_QUALITY = "prediction_quality"
    DATA_QUALITY = "data_quality"
    DATA_LEAKAGE = "data_leakage"
    GENERALIZATION = "generalization"
    ROBUSTNESS = "robustness"
    DRIFT = "drift"
    EXPLAINABILITY = "explainability"
    DEPLOYMENT = "deployment"
    RELIABILITY = "reliability"


class EvidenceItem(MetrivaDomainModel):
    """Single directly observed measurement or structured finding backing a diagnosis."""

    source_engine: str
    metric_or_field: str
    observed_value: str | int | float | bool | None = None
    summary: str


class RootCauseCandidate(MetrivaDomainModel):
    """Candidate root cause strictly separated from verified observed facts."""

    cause_id: str
    title: str
    description: str
    is_confirmed: bool = False
    evidence_strength: EvidenceStrength
    supporting_evidence: list[str] = Field(default_factory=list)


class DetectedIssue(MetrivaDomainModel):
    """Traceable diagnostic issue grounded in structured MetrivaAI audit results."""

    issue_id: str
    category: IssueCategory
    title: str
    description: str
    severity: SeverityLevel
    observed_evidence: list[EvidenceItem] = Field(default_factory=list)
    possible_explanations: list[str] = Field(default_factory=list)
    root_causes: list[RootCauseCandidate] = Field(default_factory=list)
    evidence_strength: EvidenceStrength
    source_engine: str
    related_metric_or_finding: str


class AdvisorRecommendation(MetrivaDomainModel):
    """Prioritized actionable recommendation traced to detected issues and evidence."""

    recommendation_id: str
    rule_id: str
    title: str
    description: str
    category: IssueCategory
    priority: RecommendationPriority
    severity: SeverityLevel
    priority_explanation: str
    why_recommended: str
    supporting_evidence: list[str] = Field(default_factory=list)
    suggested_action: str
    expected_benefit: str
    implementation_difficulty: ImplementationDifficulty = ImplementationDifficulty.MEDIUM
    related_issue_ids: list[str] = Field(default_factory=list)
    source_engine: str


class AdvisorResult(MetrivaDomainModel):
    """Complete JSON-safe result emitted by ImprovementAdvisorEngine."""

    advisor_id: str = Field(default_factory=lambda: str(uuid4()))
    model_name: str | None = None
    analyzed_sources: list[str] = Field(default_factory=list)
    unavailable_sources: dict[str, str] = Field(default_factory=dict)
    issues: list[DetectedIssue] = Field(default_factory=list)
    root_causes: list[RootCauseCandidate] = Field(default_factory=list)
    recommendations: list[AdvisorRecommendation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    unsupported_analyses: dict[str, str] = Field(default_factory=dict)
    provider_used: str = "deterministic_rule_engine"
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    generated_at: datetime

    @field_validator("duration_seconds")
    @classmethod
    def _check_dur(cls, value: float) -> float:
        return validate_finite_float(value, "duration_seconds")

    @field_validator("generated_at")
    @classmethod
    def _check_ts(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "generated_at")

    def summary(self) -> str:
        """Return a concise readable summary of detected issues and prioritized actions."""
        lines = [
            f"AdvisorResult | sources={len(self.analyzed_sources)} | "
            f"issues={len(self.issues)} | recommendations={len(self.recommendations)}"
        ]
        for rec in self.recommendations[:5]:
            lines.append(
                f"  - [{rec.priority.value.upper()}] {rec.title}: {rec.suggested_action}"
            )
        if not self.recommendations:
            lines.append("  - No critical or actionable improvement issues detected.")
        return "\n".join(lines)


class HealthDimensionScore(MetrivaDomainModel):
    """Normalized 0-100 health score and transparency metadata for a single dimension."""

    dimension: str
    available: bool
    score: float | None = Field(default=None, ge=0.0, le=100.0)
    status: HealthStatus
    configured_weight: float = Field(ge=0.0)
    effective_weight: float = Field(ge=0.0)
    weighted_contribution: float | None = Field(default=None, ge=0.0, le=100.0)
    evidence: list[str] = Field(default_factory=list)
    explanation: str
    normalization_method: str
    unavailable_reason: str | None = None

    @field_validator("score", "configured_weight", "effective_weight", "weighted_contribution")
    @classmethod
    def _check_floats(cls, value: float | None) -> float | None:
        return _opt_finite(value, "health_dimension_value")


class ModelHealthResult(MetrivaDomainModel):
    """Complete JSON-safe multi-dimensional Model Health Score contract."""

    health_id: str = Field(default_factory=lambda: str(uuid4()))
    model_name: str | None = None
    overall_score: float | None = Field(default=None, ge=0.0, le=100.0)
    status: HealthStatus
    dimension_scores: dict[str, HealthDimensionScore] = Field(default_factory=dict)
    dimension_weights: HealthWeights
    effective_weights: dict[str, float] = Field(default_factory=dict)
    evaluated_dimension_count: int = Field(ge=0)
    total_dimension_count: int = Field(default=6, ge=1)
    score_coverage: float = Field(ge=0.0, le=1.0)
    missing_dimensions: dict[str, str] = Field(default_factory=dict)
    main_concerns: list[str] = Field(default_factory=list)
    top_recommendations: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    explanation: str
    methodology: str
    warnings: list[str] = Field(default_factory=list)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    calculated_at: datetime

    @field_validator("overall_score", "score_coverage", "duration_seconds")
    @classmethod
    def _check_scalars(cls, value: float | None) -> float | None:
        return _opt_finite(value, "model_health_value")

    @field_validator("calculated_at")
    @classmethod
    def _check_ts(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "calculated_at")

    def summary(self) -> str:
        """Return transparent multi-line health summary formatting score and dimensions."""
        overall_str = (
            f"{round(self.overall_score):.0f}/100 ({self.status.value.upper()})"
            if self.overall_score is not None
            else "INCONCLUSIVE (insufficient evidence)"
        )
        lines = [
            f"Overall Health Score: {overall_str}",
            f"Coverage: {self.evaluated_dimension_count}/{self.total_dimension_count} dimensions "
            f"({self.score_coverage * 100.0:.0f}% weight coverage)",
            "",
        ]
        labels = {
            "prediction_quality": "Prediction Quality",
            "generalization": "Generalization",
            "data_quality": "Data Quality",
            "robustness": "Robustness",
            "reliability": "Reliability",
            "deployment_performance": "Deployment Performance",
        }
        for key, title in labels.items():
            dim = self.dimension_scores.get(key)
            if dim is not None and dim.available and dim.score is not None:
                lines.append(f"{title}: {round(dim.score):.0f}/100 ({dim.status.value})")
            else:
                reason = dim.unavailable_reason if dim else "unavailable"
                lines.append(f"{title}: unavailable ({reason})")

        if self.main_concerns:
            lines.append("")
            lines.append("Main concerns:")
            for concern in self.main_concerns[:6]:
                lines.append(f"- {concern}")

        if self.top_recommendations:
            lines.append("")
            lines.append("Top recommendations:")
            for idx, rec in enumerate(self.top_recommendations[:5], start=1):
                lines.append(f"{idx}. {rec}")

        return "\n".join(lines)


__all__ = [
    "AdvisorRecommendation",
    "AdvisorResult",
    "DetectedIssue",
    "EvidenceItem",
    "HealthDimensionScore",
    "IssueCategory",
    "ModelHealthResult",
    "RootCauseCandidate",
]
