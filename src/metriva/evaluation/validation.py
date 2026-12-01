"""Input and output validation helpers for the MetrivaAI Evaluation Engine."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import numpy.typing as npt

from metriva.core.enums import TaskType
from metriva.evaluation.exceptions import DatasetError, EvaluationError, ValidationError


class MissingValuePolicy(str, Enum):
    """Explicit policy controlling missing values in evaluation inputs."""

    RAISE = "raise"
    DROP_EXPLICIT = "drop_explicit"


@dataclass(frozen=True)
class PreparedInputs:
    """Validated, non-mutated evaluation inputs ready for inference and scoring."""

    X_for_adapter: Any
    X_array: npt.NDArray[Any] | None
    y_true: npt.NDArray[Any] | None
    sample_count: int
    excluded_sample_count: int
    warnings: list[str]


def _is_pandas_dataframe(obj: Any) -> bool:
    cls = type(obj)
    return cls.__name__ == "DataFrame" and cls.__module__.startswith("pandas")


def _is_pandas_series(obj: Any) -> bool:
    cls = type(obj)
    return cls.__name__ == "Series" and cls.__module__.startswith("pandas")


def _row_count(obj: Any, name: str) -> int:
    if obj is None:
        raise DatasetError(f"Input '{name}' must not be None.", context={"field": name})
    if isinstance(obj, Mapping):
        if not obj:
            raise DatasetError(
                f"Input '{name}' mapping must not be empty.",
                context={"field": name},
            )
        first_val = next(iter(obj.values()))
        return _row_count(first_val, name)
    if hasattr(obj, "shape") and isinstance(obj.shape, tuple):
        if len(obj.shape) == 0:
            raise DatasetError(
                f"Input '{name}' must be non-scalar, got 0D scalar.",
                context={"field": name},
            )
        return int(obj.shape[0])
    try:
        length = len(obj)
    except TypeError as exc:
        raise DatasetError(
            f"Input '{name}' does not support length/sample-count inspection.",
            context={"field": name},
            cause=exc,
        ) from exc
    return int(length)


def _missing_mask_for_2d(obj: Any) -> npt.NDArray[Any] | None:
    """Compute a per-row boolean mask of missing values when inspectable."""
    if isinstance(obj, Mapping):
        return None
    if _is_pandas_dataframe(obj):
        return np.asarray(obj.isna().any(axis=1).to_numpy(), dtype=bool)
    try:
        arr = np.asarray(obj)
    except Exception:
        return None
    if arr.ndim == 0:
        return None
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if np.issubdtype(arr.dtype, np.number):
        axes = tuple(range(1, arr.ndim))
        return np.asarray(~np.isfinite(arr).all(axis=axes), dtype=bool)
    if arr.dtype == object and arr.ndim == 2:
        row_missing = np.zeros(arr.shape[0], dtype=bool)
        for idx in range(arr.shape[0]):
            for val in arr[idx]:
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    row_missing[idx] = True
                    break
        return row_missing
    return None


def _missing_mask_for_targets(arr: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Compute a per-sample boolean mask for missing or non-finite target values."""
    if arr.ndim == 1:
        if np.issubdtype(arr.dtype, np.number):
            return np.asarray(~np.isfinite(arr), dtype=bool)
        missing_flags = [
            val is None or (isinstance(val, float) and np.isnan(val)) for val in arr
        ]
        return np.asarray(missing_flags, dtype=bool)

    if np.issubdtype(arr.dtype, np.number):
        return np.asarray(~np.isfinite(arr).all(axis=1), dtype=bool)
    row_missing = np.zeros(arr.shape[0], dtype=bool)
    for idx in range(arr.shape[0]):
        for val in arr[idx]:
            if val is None or (isinstance(val, float) and np.isnan(val)):
                row_missing[idx] = True
                break
    return row_missing


def _slice_rows(obj: Any, keep_mask: npt.NDArray[Any]) -> Any:
    """Return a non-mutated subset of rows matching keep_mask."""
    if isinstance(obj, Mapping):
        return {k: _slice_rows(v, keep_mask) for k, v in obj.items()}
    if _is_pandas_dataframe(obj) or _is_pandas_series(obj):
        return obj.loc[keep_mask]
    if isinstance(obj, np.ndarray):
        return obj[keep_mask]
    if isinstance(obj, list):
        return [item for item, keep in zip(obj, keep_mask, strict=True) if keep]
    if isinstance(obj, tuple):
        return tuple(item for item, keep in zip(obj, keep_mask, strict=True) if keep)
    arr = np.asarray(obj)
    return arr[keep_mask]


def prepare_evaluation_inputs(
    X_test: Any,
    y_test: Any,
    *,
    task_type: TaskType,
    missing_value_policy: MissingValuePolicy = MissingValuePolicy.RAISE,
) -> PreparedInputs:
    """Validate X_test and y_test without mutating or silently dropping samples."""
    n_samples = _row_count(X_test, "X_test")
    if n_samples == 0:
        raise DatasetError("Evaluation input 'X_test' contains 0 samples.")

    if task_type != TaskType.CLUSTERING and y_test is None:
        raise ValidationError(
            f"'y_test' is required for task type '{task_type.value}'.",
            context={"task_type": task_type.value},
        )

    y_array: npt.NDArray[Any] | None = None
    if y_test is not None:
        y_samples = _row_count(y_test, "y_test")
        if y_samples != n_samples:
            raise DatasetError(
                f"Sample count mismatch: X_test has {n_samples} samples, "
                f"but y_test has {y_samples} samples.",
                context={"x_samples": n_samples, "y_samples": y_samples},
            )
        raw_y = (
            y_test.to_numpy()
            if _is_pandas_series(y_test) or _is_pandas_dataframe(y_test)
            else y_test
        )
        y_array = np.asarray(raw_y)

    x_missing = _missing_mask_for_2d(X_test)
    y_missing = _missing_mask_for_targets(y_array) if y_array is not None else None

    combined_missing = np.zeros(n_samples, dtype=bool)
    if x_missing is not None:
        combined_missing |= x_missing
    if y_missing is not None:
        combined_missing |= y_missing

    missing_count = int(combined_missing.sum())
    warnings: list[str] = []
    X_adapter_input = X_test
    excluded_count = 0

    if missing_count > 0:
        if missing_value_policy == MissingValuePolicy.RAISE:
            raise DatasetError(
                f"Found {missing_count} sample(s) with missing or non-finite values under "
                "missing_value_policy='raise'.",
                context={"missing_sample_count": missing_count},
            )
        keep_mask = ~combined_missing
        kept_count = int(keep_mask.sum())
        if kept_count == 0:
            raise DatasetError("All samples were excluded due to missing or non-finite values.")
        X_adapter_input = _slice_rows(X_test, keep_mask)
        if y_array is not None:
            y_array = y_array[keep_mask]
        excluded_count = missing_count
        n_samples = kept_count
        warnings.append(
            f"Explicitly excluded {excluded_count} sample(s) with missing or non-finite values "
            "(missing_value_policy='drop_explicit')."
        )

    try:
        x_arr = np.asarray(
            X_adapter_input.to_numpy()
            if _is_pandas_dataframe(X_adapter_input)
            else X_adapter_input
        )
    except Exception:
        x_arr = None

    return PreparedInputs(
        X_for_adapter=X_adapter_input,
        X_array=x_arr,
        y_true=y_array,
        sample_count=n_samples,
        excluded_sample_count=excluded_count,
        warnings=warnings,
    )


def validate_prediction_outputs(
    y_pred: npt.NDArray[Any],
    *,
    expected_samples: int,
    task_type: TaskType,
    y_true: npt.NDArray[Any] | None = None,
) -> npt.NDArray[Any]:
    """Validate prediction sample count, dimensions, and numeric finiteness."""
    if y_pred.ndim == 0 or y_pred.shape[0] != expected_samples:
        actual = 0 if y_pred.ndim == 0 else int(y_pred.shape[0])
        raise EvaluationError(
            f"Prediction sample count mismatch: expected {expected_samples}, got {actual}.",
            context={"expected_samples": expected_samples, "actual_samples": actual},
        )

    if task_type in (TaskType.REGRESSION, TaskType.TIME_SERIES_FORECASTING):
        if not np.issubdtype(y_pred.dtype, np.number):
            raise EvaluationError("Regression/forecasting predictions must be numeric.")
        if not np.isfinite(y_pred).all():
            raise EvaluationError(
                "Regression/forecasting predictions contain NaN or infinite values."
            )
        if y_true is not None:
            if y_true.ndim == 1 and y_pred.ndim == 2 and y_pred.shape[1] == 1:
                y_pred = y_pred.ravel()
            elif y_true.ndim == 2 and y_true.shape[1] == 1 and y_pred.ndim == 1:
                pass
            elif y_true.shape != y_pred.shape:
                raise EvaluationError(
                    f"Regression target and prediction shape mismatch: "
                    f"y_true={y_true.shape}, y_pred={y_pred.shape}.",
                    context={
                        "y_true_shape": list(y_true.shape),
                        "y_pred_shape": list(y_pred.shape),
                    },
                )
    elif task_type in (
        TaskType.BINARY_CLASSIFICATION,
        TaskType.MULTICLASS_CLASSIFICATION,
        TaskType.IMAGE_CLASSIFICATION,
        TaskType.TEXT_CLASSIFICATION,
        TaskType.SENTIMENT_ANALYSIS,
        TaskType.TIME_SERIES_ANOMALY_DETECTION,
    ):
        if y_pred.ndim == 2 and y_pred.shape[1] == 1:
            y_pred = y_pred.ravel()
        elif y_pred.ndim != 1:
            raise EvaluationError(
                f"Expected 1D class predictions for '{task_type.value}', got shape {y_pred.shape}.",
                context={"prediction_shape": list(y_pred.shape)},
            )
    elif task_type == TaskType.MULTILABEL_CLASSIFICATION:
        if y_pred.ndim != 2:
            raise EvaluationError(
                f"Expected 2D indicator predictions for multilabel classification, "
                f"got shape {y_pred.shape}.",
                context={"prediction_shape": list(y_pred.shape)},
            )
        if y_true is not None and y_true.shape != y_pred.shape:
            raise EvaluationError(
                f"Multilabel shape mismatch: y_true={y_true.shape}, y_pred={y_pred.shape}."
            )
    elif task_type == TaskType.CLUSTERING:
        if y_pred.ndim == 2 and y_pred.shape[1] == 1:
            y_pred = y_pred.ravel()
        elif y_pred.ndim != 1:
            raise EvaluationError(
                f"Expected 1D cluster assignments, got shape {y_pred.shape}.",
                context={"prediction_shape": list(y_pred.shape)},
            )

    return y_pred


def validate_probability_outputs(
    y_proba: npt.NDArray[Any],
    *,
    expected_samples: int,
    task_type: TaskType,
) -> npt.NDArray[Any]:
    """Validate probability output dimensions, range [0, 1], and normalization."""
    if not np.issubdtype(y_proba.dtype, np.number):
        raise EvaluationError("Predicted probabilities must be numeric.")
    if y_proba.ndim not in (1, 2) or y_proba.shape[0] != expected_samples:
        raise EvaluationError(
            f"Probability array shape {y_proba.shape} does not match sample count "
            f"{expected_samples}.",
            context={"proba_shape": list(y_proba.shape), "expected_samples": expected_samples},
        )
    if not np.isfinite(y_proba).all():
        raise EvaluationError("Predicted probabilities contain NaN or infinite values.")
    if np.any(y_proba < -1e-7) or np.any(y_proba > 1.0 + 1e-7):
        raise EvaluationError(
            "Predicted probabilities must lie within [0.0, 1.0].",
            context={
                "min_value": float(np.min(y_proba)),
                "max_value": float(np.max(y_proba)),
            },
        )

    # Clip tiny floating-point overshoot (e.g. 1.00000001) without altering valid probs.
    clipped: npt.NDArray[Any] = np.asarray(
        np.clip(y_proba.astype(float, copy=False), 0.0, 1.0),
        dtype=float,
    )

    if clipped.ndim == 2 and task_type != TaskType.MULTILABEL_CLASSIFICATION:
        if clipped.shape[1] == 0:
            raise EvaluationError("Probability array has 0 columns.")
        if clipped.shape[1] >= 2:
            row_sums = clipped.sum(axis=1)
            if not np.allclose(row_sums, 1.0, atol=1e-3):
                raise EvaluationError(
                    "Probability rows must sum to 1.0 within tolerance (1e-3).",
                    context={
                        "min_row_sum": float(np.min(row_sums)),
                        "max_row_sum": float(np.max(row_sums)),
                    },
                )
    return clipped


__all__ = [
    "MissingValuePolicy",
    "PreparedInputs",
    "prepare_evaluation_inputs",
    "validate_prediction_outputs",
    "validate_probability_outputs",
]
