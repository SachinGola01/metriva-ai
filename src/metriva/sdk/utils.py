"""Lightweight SDK utility helpers for evaluation config inference and environment checks."""

from __future__ import annotations

import importlib.util
import platform
from collections.abc import Sequence
from typing import Any

from metriva._version import __version__
from metriva.core.enums import FrameworkType, TaskType
from metriva.core.models import EvaluationConfig
from metriva.core.validation import normalize_task_type
from metriva.sdk.exceptions import UnsupportedModelError

_DEFAULT_METRIC_BY_TASK: dict[TaskType, str] = {
    TaskType.BINARY_CLASSIFICATION: "accuracy",
    TaskType.MULTICLASS_CLASSIFICATION: "accuracy",
    TaskType.MULTILABEL_CLASSIFICATION: "f1_samples",
    TaskType.REGRESSION: "rmse",
    TaskType.CLUSTERING: "silhouette",
    TaskType.IMAGE_CLASSIFICATION: "accuracy",
    TaskType.OBJECT_DETECTION: "map",
    TaskType.TEXT_CLASSIFICATION: "f1_macro",
    TaskType.SENTIMENT_ANALYSIS: "f1_macro",
    TaskType.TIME_SERIES_FORECASTING: "rmse",
    TaskType.TIME_SERIES_ANOMALY_DETECTION: "f1",
}

_OPTIONAL_PACKAGES: tuple[str, ...] = (
    "pandas",
    "yaml",
    "torch",
    "tensorflow",
    "xgboost",
    "lightgbm",
    "onnxruntime",
    "shap",
    "reportlab",
)


def default_metric_for_task(task_type: TaskType) -> str:
    """Return the canonical built-in default primary metric for a TaskType."""
    return _DEFAULT_METRIC_BY_TASK.get(task_type, "accuracy")


def normalize_optional_framework(framework: FrameworkType | str | None) -> FrameworkType | None:
    """Normalize an optional FrameworkType enum or case-insensitive string."""
    if framework is None:
        return None
    if isinstance(framework, FrameworkType):
        return framework
    normalized = str(framework).strip().lower()
    try:
        return FrameworkType(normalized)
    except ValueError as exc:
        valid = ", ".join(fw.value for fw in FrameworkType)
        raise UnsupportedModelError(
            f"Unsupported framework {framework!r}. Expected one of: {valid}.",
            context={"framework": str(framework)},
            cause=exc,
        ) from exc


def build_evaluation_config(
    *,
    evaluation_config: EvaluationConfig | None = None,
    task_type: TaskType | str | None = None,
    inferred_model_task: TaskType | None = None,
    default_task: TaskType = TaskType.BINARY_CLASSIFICATION,
    primary_metric: str | None = None,
    additional_metrics: Sequence[str] | None = None,
    target_column: str | None = None,
    positive_label: str | int | float | bool | None = None,
    random_seed: int = 42,
    evaluation_options: dict[str, Any] | None = None,
) -> EvaluationConfig:
    """Resolve an EvaluationConfig from explicit config or ergonomic SDK kwargs."""
    if evaluation_config is not None:
        return evaluation_config

    resolved_task = (
        normalize_task_type(task_type)
        if task_type is not None
        else (inferred_model_task or default_task)
    )
    resolved_metric = primary_metric or default_metric_for_task(resolved_task)
    return EvaluationConfig(
        task_type=resolved_task,
        primary_metric=resolved_metric,
        additional_metrics=list(additional_metrics) if additional_metrics is not None else [],
        target_column=target_column,
        positive_label=positive_label,
        random_seed=random_seed,
        evaluation_options=dict(evaluation_options) if evaluation_options else {},
    )


def get_environment_info() -> dict[str, Any]:
    """Inspect runtime and optional dependency availability without importing heavy frameworks."""
    optional_available = {
        pkg: (importlib.util.find_spec(pkg) is not None) for pkg in _OPTIONAL_PACKAGES
    }
    return {
        "metriva_version": __version__,
        "python_version": platform.python_version(),
        "platform": platform.system(),
        "local_first": True,
        "optional_dependencies": optional_available,
    }


__all__ = [
    "build_evaluation_config",
    "default_metric_for_task",
    "get_environment_info",
    "normalize_optional_framework",
]
