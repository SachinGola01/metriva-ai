"""Training vs validation evaluation orchestration & leakage-safe overlap checks."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from metriva.adapters.base import BaseModelAdapter
from metriva.core.constants import CLASSIFICATION_TASKS
from metriva.core.enums import TaskType
from metriva.core.models import EvaluationConfig, ModelMetadata
from metriva.core.validation import normalize_task_type
from metriva.evaluation.engine import EvaluationEngine
from metriva.evaluation.results import EvaluationResult
from metriva.generalization.config import GeneralizationConfig
from metriva.generalization.exceptions import GeneralizationError


@dataclass(frozen=True)
class EvaluatedSplitPair:
    """Measured EvaluationEngine results and metadata for training and validation splits."""

    task_type: TaskType
    primary_metric: str
    metrics_evaluated: list[str]
    model_metadata: ModelMetadata
    evaluation_config: EvaluationConfig
    train_result: EvaluationResult | None
    validation_result: EvaluationResult | None
    train_sample_count: int
    validation_sample_count: int
    feature_count: int | None
    overlap_count: int
    overlap_ratio: float | None
    warnings: list[str]


def _default_metric_bundle(
    task_type: TaskType,
    adapter: BaseModelAdapter,
    config: GeneralizationConfig,
    evaluation_engine: EvaluationEngine,
) -> tuple[str, list[str]]:
    """Select default primary + companion metrics tailored to classification/regression."""
    registry = evaluation_engine.metric_registry
    caps = adapter.get_capabilities()

    if config.primary_metric is not None:
        primary = config.primary_metric.strip().lower()
    elif task_type in CLASSIFICATION_TASKS:
        primary = "accuracy" if task_type != TaskType.MULTILABEL_CLASSIFICATION else "f1_samples"
    elif task_type == TaskType.REGRESSION:
        primary = "rmse"
    else:
        primary = "silhouette"

    if not registry.has(primary):
        raise GeneralizationError(
            f"Unsupported primary metric '{primary}'.",
            context={"primary_metric": primary, "task_type": task_type.value},
        )
    if not registry.is_compatible(primary, task_type):
        raise GeneralizationError(
            f"Metric '{primary}' is incompatible with task_type '{task_type.value}'.",
            context={"primary_metric": primary, "task_type": task_type.value},
        )

    companions: list[str] = []
    if task_type in (TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION):
        candidates = ["accuracy", "balanced_accuracy"]
        if task_type == TaskType.BINARY_CLASSIFICATION:
            candidates.extend(["precision", "recall", "f1"])
        else:
            candidates.extend(["precision_macro", "recall_macro", "f1_macro"])
        if caps.predict_proba or caps.decision_function:
            candidates.append("roc_auc")
    elif task_type == TaskType.REGRESSION:
        candidates = ["mae", "mse", "rmse", "r2", "explained_variance"]
    else:
        candidates = []

    for mid in [*config.additional_metrics, *candidates]:
        cleaned = mid.strip().lower()
        if cleaned == primary or cleaned in companions:
            continue
        if mid in config.additional_metrics and not registry.has(cleaned):
            raise GeneralizationError(
                f"Unsupported additional metric '{cleaned}'.",
                context={"metric": cleaned, "task_type": task_type.value},
            )
        if registry.is_compatible(cleaned, task_type):
            companions.append(cleaned)

    return primary, companions


def _infer_task_type(
    adapter: BaseModelAdapter,
    model_meta: ModelMetadata,
    config: GeneralizationConfig,
    y_train: Any,
    y_test: Any,
) -> TaskType:
    """Resolve ML TaskType from config, model metadata, or target values cleanly."""
    if config.task_type is not None:
        return config.task_type
    if model_meta.task_type is not None:
        return model_meta.task_type

    y_ref = y_train if y_train is not None else y_test
    if y_ref is not None:
        arr = np.asarray(y_ref)
        if arr.ndim == 2 and arr.shape[1] > 1:
            return TaskType.MULTILABEL_CLASSIFICATION
        flat = arr.ravel()
        if flat.dtype.kind in {"U", "S", "O", "b", "T"}:
            n_unique = len({str(v) for v in flat})
            return (
                TaskType.BINARY_CLASSIFICATION
                if n_unique <= 2
                else TaskType.MULTICLASS_CLASSIFICATION
            )
        if np.issubdtype(flat.dtype, np.integer):
            n_unique = len(np.unique(flat))
            if n_unique <= 2:
                return TaskType.BINARY_CLASSIFICATION
            if n_unique <= 20:
                return TaskType.MULTICLASS_CLASSIFICATION
        if np.issubdtype(flat.dtype, np.floating):
            return TaskType.REGRESSION

    inferred_task = adapter.inspect_metadata().task_type or TaskType.BINARY_CLASSIFICATION
    return normalize_task_type(inferred_task)


def _feature_count(data: Any, meta: ModelMetadata) -> int | None:
    if meta.input_features:
        return len(meta.input_features)
    if data is not None and hasattr(data, "shape") and isinstance(data.shape, tuple):
        if len(data.shape) >= 2:
            return int(data.shape[1])
        if len(data.shape) == 1:
            return 1
    return None


def _sample_count(data: Any) -> int:
    if data is None:
        return 0
    if hasattr(data, "shape") and isinstance(data.shape, tuple) and data.shape:
        return int(data.shape[0])
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        return len(data)
    return 0


def compute_train_test_overlap(X_train: Any, X_test: Any) -> tuple[int, float | None]:
    """Check non-mutating exact feature-row overlap between train and validation splits."""
    if X_train is None or X_test is None:
        return 0, None

    try:
        arr_tr = np.asarray(X_train, dtype=object)
        arr_te = np.asarray(X_test, dtype=object)
    except Exception:
        return 0, None

    if arr_tr.ndim == 1:
        arr_tr = arr_tr.reshape(-1, 1)
    if arr_te.ndim == 1:
        arr_te = arr_te.reshape(-1, 1)
    if arr_tr.ndim != 2 or arr_te.ndim != 2 or arr_tr.shape[0] == 0 or arr_te.shape[0] == 0:
        return 0, None
    if arr_tr.shape[1] != arr_te.shape[1]:
        return 0, None

    # Cap overlap check to avoid O(N^2) work on huge matrices.
    if arr_tr.shape[0] > 50000 or arr_te.shape[0] > 50000:
        return 0, None

    def _row_hash(row: np.ndarray[Any, Any]) -> bytes:
        tokens = "|".join("<NA>" if v is None else repr(v) for v in row.tolist())
        return hashlib.blake2b(tokens.encode("utf-8"), digest_size=16).digest()

    train_hashes = {_row_hash(arr_tr[i]) for i in range(arr_tr.shape[0])}
    overlap = sum(1 for i in range(arr_te.shape[0]) if _row_hash(arr_te[i]) in train_hashes)
    return overlap, float(overlap / arr_te.shape[0])


def evaluate_train_and_validation(
    adapter: BaseModelAdapter,
    *,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    config: GeneralizationConfig,
    evaluation_engine: EvaluationEngine,
    model_metadata: ModelMetadata | None = None,
    positive_label: str | int | float | bool | None = None,
) -> EvaluatedSplitPair:
    """Evaluate model performance safely on training and validation/test splits."""
    meta = model_metadata or adapter.inspect_metadata()
    task_type = _infer_task_type(adapter, meta, config, y_train, y_test)
    primary_metric, companions = _default_metric_bundle(
        task_type, adapter, config, evaluation_engine
    )

    eval_cfg = EvaluationConfig(
        task_type=task_type,
        primary_metric=primary_metric,
        additional_metrics=companions,
        positive_label=positive_label,
        random_seed=config.random_seed,
        evaluation_options=dict(config.evaluation_options),
    )

    warnings: list[str] = []
    train_n = _sample_count(X_train)
    test_n = _sample_count(X_test)

    train_result: EvaluationResult | None = None
    if X_train is None or y_train is None:
        warnings.append(
            "Training dataset or labels missing; training performance was not fabricated "
            "and generalization gap cannot be computed."
        )
    elif train_n == 0:
        warnings.append("Training dataset contains 0 samples; skipping training evaluation.")
    else:
        train_result = evaluation_engine.evaluate(
            adapter=adapter,
            X_test=X_train,
            y_test=y_train,
            config=eval_cfg,
            model_metadata=meta,
        )

    validation_result: EvaluationResult | None = None
    if X_test is None or y_test is None:
        warnings.append(
            "Validation/test dataset or labels missing; held-out validation performance "
            "is unavailable."
        )
    elif test_n == 0:
        warnings.append(
            "Validation/test dataset contains 0 samples; skipping validation evaluation."
        )
    else:
        validation_result = evaluation_engine.evaluate(
            adapter=adapter,
            X_test=X_test,
            y_test=y_test,
            config=eval_cfg,
            model_metadata=meta,
        )

    overlap_count = 0
    overlap_ratio: float | None = None
    if (
        config.check_train_test_overlap
        and train_result is not None
        and validation_result is not None
    ):
        overlap_count, overlap_ratio = compute_train_test_overlap(X_train, X_test)
        if overlap_count > 0 and overlap_ratio is not None:
            warnings.append(
                f"Detected {overlap_count} exact overlapping feature row(s) between training and "
                f"validation sets ({overlap_ratio:.1%} of validation samples); "
                "possible data leakage."
            )

    return EvaluatedSplitPair(
        task_type=task_type,
        primary_metric=primary_metric,
        metrics_evaluated=[primary_metric, *companions],
        model_metadata=meta,
        evaluation_config=eval_cfg,
        train_result=train_result,
        validation_result=validation_result,
        train_sample_count=train_n,
        validation_sample_count=test_n,
        feature_count=_feature_count(X_train if X_train is not None else X_test, meta),
        overlap_count=overlap_count,
        overlap_ratio=overlap_ratio,
        warnings=warnings,
    )


__all__ = [
    "EvaluatedSplitPair",
    "compute_train_test_overlap",
    "evaluate_train_and_validation",
]
