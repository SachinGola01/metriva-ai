"""Reusable, deterministic validation utilities for MetrivaAI Core contracts."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from metriva.core.constants import (
    ALL_KNOWN_METRICS,
    CLASSIFICATION_TASKS,
    DOMAIN_ALIASES,
    DOMAIN_TASK_MAP,
    TASK_METRIC_MAP,
    TASK_TYPE_ALIASES,
)
from metriva.core.enums import AuditModule, ModelDomain, TaskType
from metriva.core.exceptions import ValidationError


def validate_non_empty_string(value: str, field_name: str) -> str:
    """Validate that a string is non-empty after stripping surrounding whitespace."""
    if not isinstance(value, str):
        raise ValidationError(
            f"Field '{field_name}' must be a string.",
            context={"field": field_name},
        )
    cleaned = value.strip()
    if not cleaned:
        raise ValidationError(
            f"Field '{field_name}' must not be empty.",
            context={"field": field_name},
        )
    return cleaned


def validate_finite_float(value: float, field_name: str) -> float:
    """Validate that a numeric value is finite (neither NaN nor +/-Infinity)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(
            f"Field '{field_name}' must be a finite number.",
            context={"field": field_name},
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValidationError(
            f"Field '{field_name}' must be finite (got {value!r}).",
            context={"field": field_name},
        )
    return numeric


def validate_timezone_aware(dt: datetime, field_name: str = "timestamp") -> datetime:
    """Validate that a datetime instance carries an explicit timezone offset."""
    if not isinstance(dt, datetime):
        raise ValidationError(
            f"Field '{field_name}' must be a datetime instance.",
            context={"field": field_name},
        )
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValidationError(
            f"Datetime field '{field_name}' must be timezone-aware.",
            context={"field": field_name},
        )
    return dt


def validate_timestamp_order(
    started_at: datetime,
    completed_at: datetime,
    *,
    start_field: str = "started_at",
    end_field: str = "completed_at",
) -> None:
    """Validate that both timestamps are timezone-aware and ordered chronologically."""
    start = validate_timezone_aware(started_at, start_field)
    end = validate_timezone_aware(completed_at, end_field)
    if end < start:
        raise ValidationError(
            f"'{end_field}' must not be earlier than '{start_field}'.",
            context={
                "start_field": start_field,
                "end_field": end_field,
            },
        )


def validate_path(
    path: str | os.PathLike[str],
    *,
    must_exist: bool = False,
    field_name: str = "path",
) -> Path:
    """Normalize a filesystem path cleanly across Windows and Linux."""
    if isinstance(path, os.PathLike):
        raw_str = os.fspath(path)
    elif isinstance(path, str):
        raw_str = path
    else:
        raise ValidationError(
            f"Field '{field_name}' must be a string or path-like object.",
            context={"field": field_name},
        )
    if not isinstance(raw_str, str):
        raise ValidationError(
            f"Field '{field_name}' must resolve to a string path.",
            context={"field": field_name},
        )

    cleaned = raw_str.strip()
    if not cleaned or "\x00" in cleaned:
        raise ValidationError(
            f"Field '{field_name}' is not a valid filesystem path.",
            context={"field": field_name},
        )

    normalized = Path(cleaned)
    if must_exist and not normalized.exists():
        raise ValidationError(
            f"Path for '{field_name}' does not exist: {normalized}",
            context={"field": field_name, "path": str(normalized)},
        )
    return normalized


def normalize_model_domain(value: ModelDomain | str) -> ModelDomain:
    """Normalize a ModelDomain enum, string, or alias."""
    if isinstance(value, ModelDomain):
        return value
    if not isinstance(value, str):
        raise ValidationError(
            f"Domain must be a ModelDomain or string (got {type(value).__name__}).",
            context={"field": "domain"},
        )
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in DOMAIN_ALIASES:
        return DOMAIN_ALIASES[normalized]
    try:
        return ModelDomain(normalized)
    except ValueError as exc:
        supported = ", ".join(item.value for item in ModelDomain)
        raise ValidationError(
            f"Unsupported model domain '{value}'. Expected one of: {supported}.",
            context={"field": "domain", "value": value},
            cause=exc,
        ) from exc


def infer_domain_from_task(task_type: TaskType) -> ModelDomain:
    """Return canonical ModelDomain owning a TaskType."""
    for domain, tasks in DOMAIN_TASK_MAP.items():
        if task_type in tasks:
            return domain
    return ModelDomain.TABULAR


def normalize_task_type(value: TaskType | str) -> TaskType:
    """Normalize a TaskType enum, value string, or recognized alias."""
    if isinstance(value, TaskType):
        return value
    if not isinstance(value, str):
        raise ValidationError(
            f"Task type must be a TaskType or string (got {type(value).__name__}).",
            context={"field": "task_type"},
        )
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in TASK_TYPE_ALIASES:
        return TASK_TYPE_ALIASES[normalized]
    try:
        return TaskType(normalized)
    except ValueError as exc:
        supported = ", ".join(item.value for item in TaskType)
        raise ValidationError(
            f"Unsupported task type '{value}'. Expected one of: {supported}.",
            context={"field": "task_type", "value": value},
            cause=exc,
        ) from exc


def validate_unique_strings(values: Sequence[str], field_name: str) -> list[str]:
    """Validate that a sequence of strings contains non-empty, unique entries."""
    seen: set[str] = set()
    result: list[str] = []
    for item in values:
        cleaned = validate_non_empty_string(item, field_name)
        if cleaned in seen:
            raise ValidationError(
                f"Field '{field_name}' contains duplicate entry: '{cleaned}'.",
                context={"field": field_name, "duplicate": cleaned},
            )
        seen.add(cleaned)
        result.append(cleaned)
    return result


def _validate_single_metric(
    metric: str,
    task_type: TaskType,
    *,
    allow_custom_metrics: bool,
    explicit_custom_set: set[str],
) -> str:
    """Validate one metric name against a TaskType and custom-metric settings."""
    normalized = validate_non_empty_string(metric, "metric").lower()
    allowed_for_task = TASK_METRIC_MAP[task_type]

    if normalized in allowed_for_task:
        return normalized

    is_explicit_custom = normalized in explicit_custom_set
    if normalized in ALL_KNOWN_METRICS and not is_explicit_custom:
        raise ValidationError(
            f"Metric '{normalized}' is incompatible with task type '{task_type.value}'.",
            context={"metric": normalized, "task_type": task_type.value},
        )

    if allow_custom_metrics or is_explicit_custom:
        return normalized

    raise ValidationError(
        f"Unknown or unsupported metric '{normalized}' for task type '{task_type.value}'. "
        "Enable 'allow_custom_metrics' or declare it in 'custom_metrics' for custom metrics.",
        context={"metric": normalized, "task_type": task_type.value},
    )


def validate_task_metric_compatibility(
    task_type: TaskType,
    primary_metric: str,
    additional_metrics: Sequence[str] = (),
    *,
    allow_custom_metrics: bool = False,
    custom_metrics: Sequence[str] = (),
) -> tuple[str, list[str]]:
    """Validate primary and additional metrics against task compatibility rules."""
    explicit_custom_set = {
        validate_non_empty_string(item, "custom_metrics").lower() for item in custom_metrics
    }

    validated_primary = _validate_single_metric(
        primary_metric,
        task_type,
        allow_custom_metrics=allow_custom_metrics,
        explicit_custom_set=explicit_custom_set,
    )

    validated_additional: list[str] = []
    seen = {validated_primary}
    for metric in additional_metrics:
        validated = _validate_single_metric(
            metric,
            task_type,
            allow_custom_metrics=allow_custom_metrics,
            explicit_custom_set=explicit_custom_set,
        )
        if validated in seen:
            raise ValidationError(
                f"Duplicate metric '{validated}' in evaluation configuration.",
                context={"metric": validated},
            )
        seen.add(validated)
        validated_additional.append(validated)

    return validated_primary, validated_additional


def validate_positive_label_for_task(
    task_type: TaskType,
    positive_label: str | int | float | bool | None,
) -> None:
    """Ensure positive_label is only specified for classification tasks."""
    if positive_label is not None and task_type not in CLASSIFICATION_TASKS:
        raise ValidationError(
            f"'positive_label' is only valid for classification tasks, not '{task_type.value}'.",
            context={"task_type": task_type.value},
        )


def validate_dataset_metadata_consistency(
    *,
    feature_count: int | None,
    feature_names: Sequence[str],
    target_column: str | None,
) -> list[str]:
    """Validate cross-field invariants on DatasetMetadata."""
    cleaned_features = validate_unique_strings(feature_names, "feature_names")
    if feature_count is not None and cleaned_features and feature_count != len(cleaned_features):
        raise ValidationError(
            f"'feature_count' ({feature_count}) does not match length of 'feature_names' "
            f"({len(cleaned_features)}).",
            context={
                "feature_count": feature_count,
                "feature_names_count": len(cleaned_features),
            },
        )
    if target_column is not None:
        cleaned_target = validate_non_empty_string(target_column, "target_column")
        if cleaned_target in cleaned_features:
            raise ValidationError(
                f"'target_column' ('{cleaned_target}') must not also appear in 'feature_names'.",
                context={"target_column": cleaned_target},
            )
    return cleaned_features


def validate_audit_modules(modules: Sequence[AuditModule]) -> list[AuditModule]:
    """Validate that enabled audit modules are non-empty and unique."""
    if not modules:
        raise ValidationError("At least one audit module must be enabled.")
    seen: set[AuditModule] = set()
    ordered: list[AuditModule] = []
    for module in modules:
        if module in seen:
            raise ValidationError(
                f"Duplicate audit module '{module.value}' in 'enabled_modules'.",
                context={"module": module.value},
            )
        seen.add(module)
        ordered.append(module)
    return ordered


def validate_experiment_scores_and_times(
    *,
    baseline_score: float | None,
    candidate_score: float | None,
    started_at: datetime | None,
    completed_at: datetime | None,
) -> None:
    """Validate OptimizationExperiment numeric scores and timestamp consistency."""
    if baseline_score is not None:
        validate_finite_float(baseline_score, "baseline_score")
    if candidate_score is not None:
        validate_finite_float(candidate_score, "candidate_score")
    if started_at is not None:
        validate_timezone_aware(started_at, "started_at")
    if completed_at is not None:
        validate_timezone_aware(completed_at, "completed_at")
        if started_at is None:
            raise ValidationError(
                "'completed_at' cannot be set when 'started_at' is None.",
                context={"field": "completed_at"},
            )
        validate_timestamp_order(started_at, completed_at)


__all__ = [
    "normalize_task_type",
    "validate_audit_modules",
    "validate_dataset_metadata_consistency",
    "validate_experiment_scores_and_times",
    "validate_finite_float",
    "validate_non_empty_string",
    "validate_path",
    "validate_positive_label_for_task",
    "validate_task_metric_compatibility",
    "validate_timestamp_order",
    "validate_timezone_aware",
    "validate_unique_strings",
]
