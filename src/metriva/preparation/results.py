"""Structured Pydantic schemas and runtime containers for data preparation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from metriva.data_quality.results import DataQualityResult
from metriva.preparation.config import (
    ModelCompatibilityStatus,
    PreparationConfig,
    PreparationMode,
    ProblemCategory,
    TransformationSafety,
)


def finite_or_none(value: float | int | None) -> float | None:
    """Sanitize numeric metrics so JSON serialization never receives NaN or Inf."""
    if value is None:
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


class ActionableErrorDetail(BaseModel):
    """Structured explanation and next step produced from a raw failure or block."""

    model_config = ConfigDict(extra="forbid")

    error_code: str
    problem_category: ProblemCategory
    what_happened: str
    why_it_happened: str
    can_auto_repair: bool = False
    requires_approval: bool = False
    recommended_action: str
    install_command: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class CompatibilityIssue(BaseModel):
    """Single compatibility or data-quality diagnostic categorized as A, B, or C."""

    model_config = ConfigDict(extra="forbid")

    issue_id: str
    category: ProblemCategory
    severity: str
    title: str
    explanation: str
    recommended_action: str
    repairable_by_data_prep: bool = False
    requires_user_approval: bool = False
    affected_columns: list[str] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)


class ModelCompatibilityReport(BaseModel):
    """Pre-prediction compatibility report separating A/B/C failure causes."""

    model_config = ConfigDict(extra="forbid")

    status: ModelCompatibilityStatus
    ready_for_audit: bool
    model_framework: str | None = None
    model_class: str | None = None
    is_pipeline: bool = False
    has_internal_preprocessing: bool = False
    has_internal_scaler: bool = False
    has_internal_encoder: bool = False
    has_internal_imputer: bool = False
    expected_feature_count: int | None = None
    actual_feature_count: int | None = None
    expected_feature_names: list[str] = Field(default_factory=list)
    actual_feature_names: list[str] = Field(default_factory=list)
    missing_required_features: list[str] = Field(default_factory=list)
    unexpected_extra_features: list[str] = Field(default_factory=list)
    order_mismatch: bool = False
    blocking_reasons: list[str] = Field(default_factory=list)
    data_quality_issues: list[CompatibilityIssue] = Field(default_factory=list)
    model_compatibility_issues: list[CompatibilityIssue] = Field(default_factory=list)
    model_limitations: list[CompatibilityIssue] = Field(default_factory=list)
    summary: str = ""


class PreparationStepSpec(BaseModel):
    """Proposed preparation step with safety posture and user-approval metadata."""

    model_config = ConfigDict(extra="forbid")

    step_id: str
    operation: str
    title: str
    description: str
    reason: str
    safety: TransformationSafety
    category: ProblemCategory = ProblemCategory.DATA_QUALITY
    target_columns: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    default_enabled_in_assisted: bool = True
    requires_approval: bool = False
    blocked_in_eval_split: bool = False
    side_effect_warning: str | None = None


class AppliedPreparationOperation(BaseModel):
    """Audit trail record for a single proposed, applied, skipped, or blocked step."""

    model_config = ConfigDict(extra="forbid")

    step_id: str
    operation: str
    status: str
    safety: TransformationSafety
    affected_columns: list[str] = Field(default_factory=list)
    rows_affected: int = 0
    details: str = ""
    fit_on_split: str = "train"


class PreparationPlan(BaseModel):
    """Ordered preparation plan separating automatic-safe vs approval-required steps."""

    model_config = ConfigDict(extra="forbid")

    mode: PreparationMode
    domain: str = "tabular"
    detected_target_column: str | None = None
    detected_time_column: str | None = None
    steps: list[PreparationStepSpec] = Field(default_factory=list)
    safe_step_ids: list[str] = Field(default_factory=list)
    approval_required_step_ids: list[str] = Field(default_factory=list)
    blocked_step_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    leakage_guards: list[str] = Field(default_factory=list)


class DatasetSnapshotSummary(BaseModel):
    """Lightweight JSON-safe structural summary before or after preparation."""

    model_config = ConfigDict(extra="forbid")

    row_count: int = 0
    column_count: int = 0
    columns: list[str] = Field(default_factory=list)
    dtypes: dict[str, str] = Field(default_factory=dict)
    missing_cell_count: int = 0
    missing_pct: float = 0.0
    duplicate_row_count: int = 0
    infinite_value_count: int = 0
    invalid_numeric_count: int = 0
    data_quality_score: float | None = None


class PreparationInspectionResult(BaseModel):
    """Complete inspection report returned before executing mutations."""

    model_config = ConfigDict(extra="forbid")

    domain: str = "tabular"
    mode: PreparationMode = PreparationMode.ASSISTED
    original_summary: DatasetSnapshotSummary
    data_quality: DataQualityResult
    compatibility: ModelCompatibilityReport | None = None
    plan: PreparationPlan
    detected_issues: list[CompatibilityIssue] = Field(default_factory=list)
    errors: list[ActionableErrorDetail] = Field(default_factory=list)


class PreparationOutcome(BaseModel):
    """Serializable provenance and before/after record of an executed preparation."""

    model_config = ConfigDict(extra="forbid")

    config: PreparationConfig
    original_summary: DatasetSnapshotSummary
    prepared_summary: DatasetSnapshotSummary
    compatibility_before: ModelCompatibilityReport | None = None
    compatibility_after: ModelCompatibilityReport | None = None
    plan: PreparationPlan
    operations: list[AppliedPreparationOperation] = Field(default_factory=list)
    approved_step_ids: list[str] = Field(default_factory=list)
    rejected_step_ids: list[str] = Field(default_factory=list)
    pending_approval_steps: list[PreparationStepSpec] = Field(default_factory=list)
    blocked_operations: list[AppliedPreparationOperation] = Field(default_factory=list)
    fitted_parameters: dict[str, Any] = Field(default_factory=dict)
    exported_paths: dict[str, str] = Field(default_factory=dict)
    random_seed: int = 42
    class_weight_recommendation: dict[str, float] | None = None
    warnings: list[str] = Field(default_factory=list)


@dataclass
class PreparedDatasetBundle:
    """In-memory runtime result carrying separated original-safe prepared splits."""

    outcome: PreparationOutcome
    train_data: Any = None
    eval_data: Any = None
    train_features: Any = None
    train_target: Any = None
    eval_features: Any = None
    eval_target: Any = None
    feature_columns: list[str] = field(default_factory=list)
    target_column: str | None = None


__all__ = [
    "ActionableErrorDetail",
    "AppliedPreparationOperation",
    "CompatibilityIssue",
    "DatasetSnapshotSummary",
    "ModelCompatibilityReport",
    "PreparationInspectionResult",
    "PreparationOutcome",
    "PreparationPlan",
    "PreparationStepSpec",
    "PreparedDatasetBundle",
    "finite_or_none",
]
