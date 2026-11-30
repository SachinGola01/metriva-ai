"""Normalized prediction execution across Phase 3 Model Adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from metriva.adapters.base import BaseModelAdapter
from metriva.core.enums import TaskType
from metriva.core.models import ModelMetadata
from metriva.evaluation.exceptions import EvaluationError, UnsupportedModelError
from metriva.evaluation.validation import validate_prediction_outputs, validate_probability_outputs


@dataclass(frozen=True)
class NormalizedPredictions:
    """Normalized NumPy predictions, optional probabilities, and decision scores."""

    y_pred: npt.NDArray[Any]
    y_proba: npt.NDArray[Any] | None
    decision_scores: npt.NDArray[Any] | None
    class_labels: list[Any]
    has_probabilities: bool
    has_decision_scores: bool
    warnings: list[str]


def _to_numpy(output: Any) -> npt.NDArray[Any]:
    """Convert adapter output (NumPy, Tensor, list) into a NumPy ndarray without mutation."""
    if hasattr(output, "detach") and callable(output.detach):
        output = output.detach()
    if hasattr(output, "cpu") and callable(output.cpu):
        output = output.cpu()
    if hasattr(output, "numpy") and callable(output.numpy):
        return np.asarray(output.numpy())
    return np.asarray(output)


def run_normalized_predictions(
    adapter: BaseModelAdapter,
    X_inputs: Any,
    *,
    task_type: TaskType,
    expected_samples: int,
    y_true: npt.NDArray[Any] | None,
    need_probabilities: bool,
    need_decision_scores: bool,
    model_metadata: ModelMetadata | None = None,
) -> NormalizedPredictions:
    """Execute model inference via adapter capabilities and normalize outputs."""
    adapter.validate_model()
    capabilities = adapter.get_capabilities()
    if capabilities.predict is not True:
        raise UnsupportedModelError(
            f"Adapter '{adapter.adapter_name}' does not support predict().",
            context={"framework": adapter.framework.value, "adapter": adapter.adapter_name},
        )

    warnings: list[str] = []

    try:
        raw_pred = adapter.predict(X_inputs)
    except Exception as exc:
        if isinstance(exc, EvaluationError):
            raise
        raise EvaluationError(
            f"Model prediction failed during evaluation: {exc}",
            context={"adapter": adapter.adapter_name},
            cause=exc,
        ) from exc

    y_pred = validate_prediction_outputs(
        _to_numpy(raw_pred),
        expected_samples=expected_samples,
        task_type=task_type,
        y_true=y_true,
    )

    class_labels: list[Any] = []
    if model_metadata is not None and "classes" in model_metadata.output_info:
        class_labels = list(model_metadata.output_info["classes"])

    y_proba: npt.NDArray[Any] | None = None
    if need_probabilities:
        if capabilities.predict_proba is True:
            try:
                raw_proba = adapter.predict_proba(X_inputs)
            except Exception as exc:
                raise EvaluationError(
                    f"Probability prediction failed during evaluation: {exc}",
                    context={"adapter": adapter.adapter_name},
                    cause=exc,
                ) from exc
            y_proba = validate_probability_outputs(
                _to_numpy(raw_proba),
                expected_samples=expected_samples,
                task_type=task_type,
            )
        else:
            warnings.append(
                f"Adapter '{adapter.adapter_name}' does not support predict_proba(); "
                "probability-based metrics will be unavailable."
            )

    decision_scores: npt.NDArray[Any] | None = None
    if need_decision_scores and y_proba is None:
        if capabilities.decision_function is True:
            try:
                raw_scores = adapter.decision_function(X_inputs)
            except Exception as exc:
                raise EvaluationError(
                    f"Decision score computation failed during evaluation: {exc}",
                    context={"adapter": adapter.adapter_name},
                    cause=exc,
                ) from exc
            arr_scores = _to_numpy(raw_scores)
            if not np.issubdtype(arr_scores.dtype, np.number) or not np.isfinite(arr_scores).all():
                raise EvaluationError("Decision scores contain non-numeric or non-finite values.")
            if arr_scores.shape[0] != expected_samples:
                raise EvaluationError(
                    f"Decision scores sample count mismatch: expected {expected_samples}, "
                    f"got {arr_scores.shape[0]}."
                )
            decision_scores = arr_scores.astype(float, copy=False)
        elif need_probabilities:
            warnings.append(
                f"Adapter '{adapter.adapter_name}' does not support decision_function()."
            )

    return NormalizedPredictions(
        y_pred=y_pred,
        y_proba=y_proba,
        decision_scores=decision_scores,
        class_labels=class_labels,
        has_probabilities=y_proba is not None,
        has_decision_scores=decision_scores is not None,
        warnings=warnings,
    )


__all__ = [
    "NormalizedPredictions",
    "run_normalized_predictions",
]
