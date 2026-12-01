"""Validated core domain contracts shared across CLI, Python SDK, and Web/Local Agent."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from metriva.core.constants import DEFAULT_AUDIT_MODULES, DEFAULT_RANDOM_SEED
from metriva.core.enums import (
    AuditModule,
    AuditStatus,
    DatasetFormat,
    ExecutionMode,
    ExperimentStatus,
    FrameworkType,
    ModelDomain,
    RecommendationCategory,
    SeverityLevel,
    TaskType,
)
from metriva.core.exceptions import ValidationError as MetrivaValidationError
from metriva.core.validation import (
    normalize_model_domain,
    normalize_task_type,
    validate_audit_modules,
    validate_dataset_metadata_consistency,
    validate_experiment_scores_and_times,
    validate_finite_float,
    validate_non_empty_string,
    validate_path,
    validate_positive_label_for_task,
    validate_task_metric_compatibility,
    validate_timestamp_order,
    validate_timezone_aware,
    validate_unique_strings,
)


class MetrivaDomainModel(BaseModel):
    """Base Pydantic v2 model for MetrivaAI Core Engine domain contracts."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )

    def to_dict(self, *, exclude_none: bool = False) -> dict[str, Any]:
        """Serialize this contract into a JSON-safe Python dictionary."""
        return dict(self.model_dump(mode="json", exclude_none=exclude_none))

    def to_json(self, *, indent: int | None = None, exclude_none: bool = False) -> str:
        """Serialize this contract into a strict JSON string."""
        return str(self.model_dump_json(indent=indent, exclude_none=exclude_none))


class EvaluationConfig(MetrivaDomainModel):
    """Configuration contract defining task, metrics, and evaluation parameters."""

    task_type: TaskType
    primary_metric: str
    additional_metrics: list[str] = Field(default_factory=list)
    target_column: str | None = None
    positive_label: str | int | float | bool | None = None
    random_seed: int = Field(default=DEFAULT_RANDOM_SEED, ge=0)
    allow_custom_metrics: bool = False
    custom_metrics: list[str] = Field(default_factory=list)
    evaluation_options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("task_type", mode="before")
    @classmethod
    def _validate_task_type(cls, value: TaskType | str) -> TaskType:
        return normalize_task_type(value)

    @field_validator("target_column")
    @classmethod
    def _validate_target_column(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_non_empty_string(value, "target_column")

    @model_validator(mode="after")
    def _validate_compatibility(self) -> EvaluationConfig:
        primary, additional = validate_task_metric_compatibility(
            self.task_type,
            self.primary_metric,
            self.additional_metrics,
            allow_custom_metrics=self.allow_custom_metrics,
            custom_metrics=self.custom_metrics,
        )
        validate_positive_label_for_task(self.task_type, self.positive_label)
        object.__setattr__(self, "primary_metric", primary)
        object.__setattr__(self, "additional_metrics", additional)
        return self


class ModelMetadata(MetrivaDomainModel):
    """Descriptor contract for an ML model without loading the model binary."""

    model_name: str
    framework: FrameworkType
    model_version: str = "0.1.0"
    model_path: Path | None = None
    task_type: TaskType | None = None
    domain: ModelDomain | None = None
    input_contract: str | None = None
    input_features: list[str] = Field(default_factory=list)
    input_schema: dict[str, str] = Field(default_factory=dict)
    output_info: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("model_name", "model_version")
    @classmethod
    def _validate_required_strings(cls, value: str, info: ValidationInfo) -> str:
        return validate_non_empty_string(value, str(info.field_name))

    @field_validator("model_path", mode="after")
    @classmethod
    def _validate_model_path(cls, value: Path | None) -> Path | None:
        if value is None:
            return None
        return validate_path(value, field_name="model_path")

    @field_validator("task_type", mode="before")
    @classmethod
    def _validate_optional_task(cls, value: TaskType | str | None) -> TaskType | None:
        if value is None:
            return None
        return normalize_task_type(value)

    @field_validator("input_features")
    @classmethod
    def _validate_input_features(cls, value: list[str]) -> list[str]:
        return validate_unique_strings(value, "input_features")

    @field_validator("created_at")
    @classmethod
    def _validate_created_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return validate_timezone_aware(value, "created_at")


class DatasetMetadata(MetrivaDomainModel):
    """Descriptor contract for an evaluation dataset without loading data rows."""

    dataset_name: str
    dataset_path: Path | None = None
    row_count: int | None = Field(default=None, ge=0)
    feature_count: int | None = Field(default=None, ge=0)
    target_column: str | None = None
    feature_names: list[str] = Field(default_factory=list)
    target_info: dict[str, Any] = Field(default_factory=dict)
    dataset_format: DatasetFormat = DatasetFormat.IN_MEMORY
    domain: ModelDomain | None = None
    timestamp_column: str | None = None
    annotation_format: str | None = None
    forecast_horizon: int | None = Field(default=None, ge=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("domain", mode="before")
    @classmethod
    def _validate_dataset_domain(cls, value: ModelDomain | str | None) -> ModelDomain | None:
        if value is None:
            return None
        return normalize_model_domain(value)

    @field_validator("dataset_name")
    @classmethod
    def _validate_dataset_name(cls, value: str) -> str:
        return validate_non_empty_string(value, "dataset_name")

    @field_validator("dataset_path", mode="after")
    @classmethod
    def _validate_dataset_path(cls, value: Path | None) -> Path | None:
        if value is None:
            return None
        return validate_path(value, field_name="dataset_path")

    @field_validator("target_column")
    @classmethod
    def _validate_target_column(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_non_empty_string(value, "target_column")

    @model_validator(mode="after")
    def _validate_consistency(self) -> DatasetMetadata:
        cleaned_features = validate_dataset_metadata_consistency(
            feature_count=self.feature_count,
            feature_names=self.feature_names,
            target_column=self.target_column,
        )
        object.__setattr__(self, "feature_names", cleaned_features)
        return self


class AuditConfig(MetrivaDomainModel):
    """Top-level job specification submitted to the shared Core Engine."""

    model: ModelMetadata
    dataset: DatasetMetadata
    evaluation: EvaluationConfig
    enabled_modules: list[AuditModule] = Field(
        default_factory=lambda: list(DEFAULT_AUDIT_MODULES)
    )
    execution_mode: ExecutionMode = ExecutionMode.LOCAL
    execution_settings: dict[str, Any] = Field(default_factory=dict)
    reporting_options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_cross_field_contracts(self) -> AuditConfig:
        validated_modules = validate_audit_modules(self.enabled_modules)
        object.__setattr__(self, "enabled_modules", validated_modules)

        if (
            self.model.task_type is not None
            and self.model.task_type != self.evaluation.task_type
        ):
            raise MetrivaValidationError(
                f"Model task_type '{self.model.task_type.value}' does not match "
                f"evaluation task_type '{self.evaluation.task_type.value}'."
            )

        if (
            self.dataset.target_column is not None
            and self.evaluation.target_column is not None
            and self.dataset.target_column != self.evaluation.target_column
        ):
            raise MetrivaValidationError(
                f"Dataset target_column '{self.dataset.target_column}' does not match "
                f"evaluation target_column '{self.evaluation.target_column}'."
            )
        return self


class AuditResult(MetrivaDomainModel):
    """Canonical result contract emitted by Core Engine audit runs."""

    audit_id: str = Field(default_factory=lambda: str(uuid4()))
    model: ModelMetadata
    dataset: DatasetMetadata
    task_type: TaskType
    metrics: dict[str, float] = Field(default_factory=dict)
    status: AuditStatus
    started_at: datetime
    completed_at: datetime
    duration_seconds: float | None = Field(default=None, ge=0.0)
    warnings: list[str] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    module_summaries: dict[str, dict[str, Any]] = Field(default_factory=dict)
    report_paths: dict[str, Path] = Field(default_factory=dict)

    @field_validator("audit_id")
    @classmethod
    def _validate_audit_id(cls, value: str) -> str:
        return validate_non_empty_string(value, "audit_id")

    @field_validator("task_type", mode="before")
    @classmethod
    def _validate_task_type(cls, value: TaskType | str) -> TaskType:
        return normalize_task_type(value)

    @field_validator("metrics")
    @classmethod
    def _validate_metrics(cls, value: dict[str, float]) -> dict[str, float]:
        validated: dict[str, float] = {}
        for name, score in value.items():
            key = validate_non_empty_string(name, "metrics")
            validated[key] = validate_finite_float(score, f"metrics[{key}]")
        return validated

    @field_validator("started_at", "completed_at")
    @classmethod
    def _validate_timestamps(cls, value: datetime, info: ValidationInfo) -> datetime:
        return validate_timezone_aware(value, str(info.field_name))

    @field_validator("report_paths", mode="after")
    @classmethod
    def _validate_report_paths(cls, value: dict[str, Path]) -> dict[str, Path]:
        normalized: dict[str, Path] = {}
        for fmt, raw_path in value.items():
            key = validate_non_empty_string(fmt, "report_paths")
            normalized[key] = validate_path(raw_path, field_name=f"report_paths[{key}]")
        return normalized

    @model_validator(mode="after")
    def _validate_audit_invariants(self) -> AuditResult:
        validate_timestamp_order(self.started_at, self.completed_at)
        if self.model.task_type is not None and self.model.task_type != self.task_type:
            raise MetrivaValidationError(
                f"AuditResult task_type '{self.task_type.value}' does not match "
                f"model task_type '{self.model.task_type.value}'."
            )
        computed_duration = (self.completed_at - self.started_at).total_seconds()
        if self.duration_seconds is None:
            object.__setattr__(self, "duration_seconds", computed_duration)
        else:
            validate_finite_float(self.duration_seconds, "duration_seconds")
        return self


class Recommendation(MetrivaDomainModel):
    """Structured diagnostic recommendation contract for the future AI Recommendation Engine."""

    recommendation_id: str = Field(default_factory=lambda: str(uuid4()))
    title: str
    description: str
    category: RecommendationCategory
    severity: SeverityLevel
    evidence: dict[str, Any] = Field(default_factory=dict)
    suggested_action: str
    expected_impact: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("recommendation_id", "title", "description", "suggested_action")
    @classmethod
    def _validate_non_empty_fields(cls, value: str, info: ValidationInfo) -> str:
        return validate_non_empty_string(value, str(info.field_name))

    @field_validator("confidence")
    @classmethod
    def _validate_confidence(cls, value: float | None) -> float | None:
        if value is None:
            return None
        return validate_finite_float(value, "confidence")


class OptimizationExperiment(MetrivaDomainModel):
    """Controlled experiment contract for the future AI Optimization Engine."""

    experiment_id: str = Field(default_factory=lambda: str(uuid4()))
    original_model_ref: str
    experiment_config: dict[str, Any] = Field(default_factory=dict)
    objective_metric: str
    baseline_score: float | None = None
    candidate_score: float | None = None
    status: ExperimentStatus = ExperimentStatus.PENDING
    trial_count: int = Field(default=0, ge=0)
    started_at: datetime | None = None
    completed_at: datetime | None = None
    best_candidate_ref: str | None = None
    warnings: list[str] = Field(default_factory=list)

    @field_validator("experiment_id", "original_model_ref", "objective_metric")
    @classmethod
    def _validate_required_strings(cls, value: str, info: ValidationInfo) -> str:
        return validate_non_empty_string(value, str(info.field_name))

    @field_validator("best_candidate_ref")
    @classmethod
    def _validate_best_candidate_ref(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_non_empty_string(value, "best_candidate_ref")

    @model_validator(mode="after")
    def _validate_experiment_state(self) -> OptimizationExperiment:
        validate_experiment_scores_and_times(
            baseline_score=self.baseline_score,
            candidate_score=self.candidate_score,
            started_at=self.started_at,
            completed_at=self.completed_at,
        )
        if self.status == ExperimentStatus.COMPLETED and self.trial_count == 0:
            raise MetrivaValidationError(
                "Completed OptimizationExperiment must record at least one trial "
                "(trial_count >= 1)."
            )
        return self


__all__ = [
    "AuditConfig",
    "AuditResult",
    "DatasetMetadata",
    "EvaluationConfig",
    "FrameworkType",
    "MetrivaDomainModel",
    "ModelMetadata",
    "OptimizationExperiment",
    "Recommendation",
    "TaskType",
]
