"""Probability validation, scoring, and calibration curve diagnostics."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import numpy.typing as npt

from metriva.core.enums import TaskType
from metriva.evaluation.exceptions import EvaluationError
from metriva.evaluation.results import (
    BinaryCurveData,
    CalibrationCurveData,
    ProbabilityEvaluationSummary,
)
from metriva.evaluation.validation import validate_probability_outputs


def _resolve_binary_positive_index(
    y_true: npt.NDArray[Any],
    class_labels: list[Any],
    positive_label: Any,
) -> tuple[Any, int]:
    """Determine positive label and corresponding probability column index."""
    if class_labels:
        if len(class_labels) != 2:
            raise EvaluationError(
                f"Binary probability evaluation expected 2 class labels, got {len(class_labels)}.",
                context={"n_classes": len(class_labels)},
            )
        if positive_label is not None:
            if positive_label not in class_labels:
                raise EvaluationError(
                    f"Configured positive_label {positive_label!r} not found in model "
                    f"class_labels {class_labels!r}."
                )
            return positive_label, class_labels.index(positive_label)
        if 1 in class_labels:
            return 1, class_labels.index(1)
        return class_labels[1], 1

    unique_true = list(np.unique(y_true))
    if positive_label is not None:
        return positive_label, 1
    if 1 in unique_true:
        return 1, 1
    if len(unique_true) == 2:
        return unique_true[1], 1
    return unique_true[0], 1


def compute_calibration_curve_and_ece(
    y_binary: npt.NDArray[Any],
    confidences: npt.NDArray[Any],
    *,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> tuple[CalibrationCurveData, float]:
    """Compute binned calibration curve and Expected Calibration Error (ECE).

    Methodology:
        Probabilities/confidences in ``[0, 1]`` are partitioned into ``n_bins``
        using either ``"uniform"`` equal-width intervals or ``"quantile"`` bins.
        For each non-empty bin ``b``, empirical accuracy ``acc_b`` and mean
        predicted confidence ``conf_b`` are computed; ``ECE`` is the sample-weighted
        average ``sum((n_b / N) * |acc_b - conf_b|)``. Empty bins store ``None``.
    """
    if n_bins < 1:
        raise EvaluationError(f"n_bins must be >= 1, got {n_bins}.")
    if strategy not in {"uniform", "quantile"}:
        raise EvaluationError(
            f"Unsupported calibration binning strategy '{strategy}'. "
            "Expected 'uniform' or 'quantile'."
        )

    if strategy == "uniform":
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        bin_edges = np.quantile(confidences, quantiles)
        bin_edges[0] = 0.0
        bin_edges[-1] = 1.0

    prob_true: list[float | None] = []
    prob_pred: list[float | None] = []
    bin_counts: list[int] = []

    total = len(y_binary)
    ece = 0.0

    for idx in range(n_bins):
        low = float(bin_edges[idx])
        high = float(bin_edges[idx + 1])
        if idx == n_bins - 1:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)

        count = int(mask.sum())
        bin_counts.append(count)
        if count == 0:
            prob_true.append(None)
            prob_pred.append(None)
        else:
            acc_b = float(np.mean(y_binary[mask]))
            conf_b = float(np.mean(confidences[mask]))
            prob_true.append(acc_b)
            prob_pred.append(conf_b)
            ece += (count / total) * abs(acc_b - conf_b)

    curve = CalibrationCurveData(
        strategy=strategy,
        n_bins=n_bins,
        bin_edges=[float(edge) for edge in bin_edges],
        prob_true=prob_true,
        prob_pred=prob_pred,
        bin_counts=bin_counts,
    )
    return curve, float(ece)


def _downsample_curve(
    xs: npt.NDArray[Any],
    ys: npt.NDArray[Any],
    thresholds: npt.NDArray[Any] | None = None,
    max_points: int = 101,
) -> tuple[list[float], list[float], list[float]]:
    """Deterministically downsample curve points while preserving start and end vertices."""
    n = len(xs)
    if n <= max_points:
        indices = np.arange(n, dtype=int)
    else:
        indices = np.unique(np.round(np.linspace(0, n - 1, max_points)).astype(int))
    x_list = [float(xs[idx]) for idx in indices]
    y_list = [float(ys[idx]) for idx in indices]
    t_list: list[float] = []
    if thresholds is not None and len(thresholds) > 0:
        for idx in indices:
            if idx < len(thresholds) and np.isfinite(thresholds[idx]):
                t_list.append(float(thresholds[idx]))
            elif t_list:
                t_list.append(t_list[-1])
            else:
                t_list.append(1.0)
    return x_list, y_list, t_list


def evaluate_probabilities(
    y_true: npt.NDArray[Any],
    y_proba: npt.NDArray[Any] | None,
    *,
    task_type: TaskType,
    class_labels: list[Any] | None = None,
    positive_label: Any = None,
    n_bins: int = 10,
    strategy: str = "uniform",
    unavailable_reason: str | None = None,
) -> ProbabilityEvaluationSummary:
    """Validate predicted probabilities and compute Brier score, Log Loss, and ECE."""
    if y_proba is None:
        return ProbabilityEvaluationSummary(
            available=False,
            unavailable_reason=unavailable_reason
            or "Model adapter does not provide probability predictions.",
        )

    validated = validate_probability_outputs(
        y_proba,
        expected_samples=len(y_true),
        task_type=task_type,
    )
    sklearn_metrics = importlib.import_module("sklearn.metrics")
    labels_list = list(class_labels) if class_labels else []
    warnings: list[str] = []

    domain_cls = (
        TaskType.IMAGE_CLASSIFICATION,
        TaskType.TEXT_CLASSIFICATION,
        TaskType.SENTIMENT_ANALYSIS,
    )
    inferred_binary = task_type in domain_cls and (
        validated.ndim == 1
        or (validated.ndim == 2 and validated.shape[1] <= 2)
    )
    if task_type == TaskType.BINARY_CLASSIFICATION or inferred_binary:
        pos_label, pos_col = _resolve_binary_positive_index(y_true, labels_list, positive_label)
        if validated.ndim == 1:
            p_pos = validated
        elif validated.shape[1] == 1:
            p_pos = validated[:, 0]
        elif validated.shape[1] == 2:
            p_pos = validated[:, pos_col]
        else:
            raise EvaluationError(
                f"Binary classification expected 1 or 2 probability columns, "
                f"got {validated.shape[1]}."
            )

        y_binary = (y_true == pos_label).astype(int)
        brier = float(sklearn_metrics.brier_score_loss(y_binary, p_pos))
        log_loss_val = float(sklearn_metrics.log_loss(y_binary, p_pos, labels=[0, 1]))

        curve, ece = compute_calibration_curve_and_ece(
            y_binary,
            p_pos,
            n_bins=n_bins,
            strategy=strategy,
        )
        roc_curve_data: BinaryCurveData | None = None
        pr_curve_data: BinaryCurveData | None = None
        if len(np.unique(y_binary)) == 2:
            fpr, tpr, roc_thr = sklearn_metrics.roc_curve(y_binary, p_pos)
            roc_auc_val = float(sklearn_metrics.roc_auc_score(y_binary, p_pos))
            rx, ry, rt = _downsample_curve(fpr, tpr, roc_thr)
            roc_curve_data = BinaryCurveData(
                curve_type="roc",
                x_label="False Positive Rate",
                y_label="True Positive Rate",
                x_values=rx,
                y_values=ry,
                thresholds=rt,
                area_under_curve=min(1.0, max(0.0, roc_auc_val)),
            )

            prec_arr, rec_arr, pr_thr = sklearn_metrics.precision_recall_curve(y_binary, p_pos)
            pr_auc_val = float(sklearn_metrics.average_precision_score(y_binary, p_pos))
            # precision_recall_curve returns recall in descending order; sort ascending by recall
            order = np.argsort(rec_arr)
            px, py, pt = _downsample_curve(rec_arr[order], prec_arr[order], None)
            if len(pr_thr) > 0 and len(order) > 0:
                pt = [float(pr_thr[min(int(i), len(pr_thr) - 1)]) for i in order[: len(px)]]
            pr_curve_data = BinaryCurveData(
                curve_type="precision_recall",
                x_label="Recall",
                y_label="Precision",
                x_values=px,
                y_values=py,
                thresholds=pt,
                area_under_curve=min(1.0, max(0.0, pr_auc_val)),
            )

        return ProbabilityEvaluationSummary(
            available=True,
            n_classes=2,
            class_labels=labels_list or sorted(list(np.unique(y_true))),
            brier_score=brier,
            log_loss=log_loss_val,
            expected_calibration_error=ece,
            calibration_curve=curve,
            roc_curve=roc_curve_data,
            pr_curve=pr_curve_data,
            warnings=warnings,
        )

    if task_type == TaskType.MULTICLASS_CLASSIFICATION or (
        task_type in domain_cls and validated.ndim == 2 and validated.shape[1] > 2
    ):
        if validated.ndim != 2 or validated.shape[1] < 2:
            raise EvaluationError(
                f"Multiclass probability evaluation requires a 2D array with >= 2 columns, "
                f"got shape {validated.shape}."
            )
        n_classes = validated.shape[1]
        if labels_list and len(labels_list) != n_classes:
            raise EvaluationError(
                f"Class label count ({len(labels_list)}) does not match probability "
                f"column count ({n_classes})."
            )
        resolved_labels = labels_list or sorted(list(np.unique(y_true)))
        if len(resolved_labels) != n_classes:
            warnings.append(
                f"Observed y_true has {len(resolved_labels)} classes while probability matrix "
                f"has {n_classes} columns; multiclass log_loss/Brier may be skipped without "
                "explicit model class_labels."
            )
            return ProbabilityEvaluationSummary(
                available=True,
                n_classes=n_classes,
                class_labels=resolved_labels,
                warnings=warnings,
            )

        log_loss_val = float(sklearn_metrics.log_loss(y_true, validated, labels=resolved_labels))
        label_to_idx = {label: idx for idx, label in enumerate(resolved_labels)}
        one_hot = np.zeros_like(validated, dtype=float)
        for row_idx, target in enumerate(y_true):
            col_idx = label_to_idx.get(target)
            if col_idx is None:
                raise EvaluationError(
                    f"Target label {target!r} missing from resolved class_labels."
                )
            one_hot[row_idx, col_idx] = 1.0
        brier_multi = float(np.mean(np.sum((one_hot - validated) ** 2, axis=1)))

        pred_indices = np.argmax(validated, axis=1)
        pred_labels = np.asarray([resolved_labels[idx] for idx in pred_indices])
        correct = (pred_labels == y_true).astype(int)
        top_conf = np.max(validated, axis=1)
        curve, ece = compute_calibration_curve_and_ece(
            correct,
            top_conf,
            n_bins=n_bins,
            strategy=strategy,
        )
        return ProbabilityEvaluationSummary(
            available=True,
            n_classes=n_classes,
            class_labels=resolved_labels,
            brier_score=brier_multi,
            log_loss=log_loss_val,
            expected_calibration_error=ece,
            calibration_curve=curve,
            warnings=warnings,
        )

    warnings.append(
        f"Calibration curve and ECE are not computed for task type '{task_type.value}'."
    )
    return ProbabilityEvaluationSummary(
        available=True,
        n_classes=validated.shape[1] if validated.ndim == 2 else None,
        warnings=warnings,
    )


__all__ = [
    "compute_calibration_curve_and_ece",
    "evaluate_probabilities",
]
