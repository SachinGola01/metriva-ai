"""Classification evaluation metrics, confusion matrix, and task evaluator."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from metriva.core.enums import TaskType
from metriva.core.models import EvaluationConfig
from metriva.evaluation.calibration import _resolve_binary_positive_index
from metriva.evaluation.exceptions import EvaluationError
from metriva.evaluation.metrics import (
    MetricCalculator,
    MetricDefinition,
    OptimizationDirection,
    PredictionType,
)
from metriva.evaluation.results import ConfusionMatrixResult, ProbabilityEvaluationSummary


@dataclass
class ClassificationContext:
    """Precomputed context shared across classification metric calculators."""

    task_type: TaskType
    y_true: npt.NDArray[Any]
    y_pred: npt.NDArray[Any]
    y_proba: npt.NDArray[Any] | None
    decision_scores: npt.NDArray[Any] | None
    class_labels: list[Any]
    positive_label: Any
    probability_summary: ProbabilityEvaluationSummary | None
    options: dict[str, Any]
    warnings: list[str]
    undefined_reasons: dict[str, str]


def _sklearn_metrics() -> Any:
    return importlib.import_module("sklearn.metrics")


def _record_undefined(ctx: ClassificationContext, metric_id: str, reason: str) -> None:
    ctx.undefined_reasons[metric_id] = reason
    if reason not in ctx.warnings:
        ctx.warnings.append(f"{metric_id}: {reason}")


def _binary_scores(
    ctx: ClassificationContext,
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]] | None:
    """Return (y_true_binary, continuous_scores) for binary ROC-AUC / PR-AUC."""
    pos_label, pos_col = _resolve_binary_positive_index(
        ctx.y_true, ctx.class_labels, ctx.positive_label
    )
    y_bin = (ctx.y_true == pos_label).astype(int)
    if ctx.y_proba is not None:
        if ctx.y_proba.ndim == 1:
            return y_bin, ctx.y_proba
        if ctx.y_proba.shape[1] == 1:
            return y_bin, ctx.y_proba[:, 0]
        if ctx.y_proba.shape[1] == 2:
            return y_bin, ctx.y_proba[:, pos_col]
    if ctx.decision_scores is not None:
        if ctx.decision_scores.ndim == 1:
            return y_bin, ctx.decision_scores
        if ctx.decision_scores.ndim == 2 and ctx.decision_scores.shape[1] == 1:
            return y_bin, ctx.decision_scores[:, 0]
    return None


def _calc_accuracy(ctx: ClassificationContext) -> float | None:
    return float(_sklearn_metrics().accuracy_score(ctx.y_true, ctx.y_pred))


def _calc_balanced_accuracy(ctx: ClassificationContext) -> float | None:
    if len(np.unique(ctx.y_true)) < 2:
        _record_undefined(ctx, "balanced_accuracy", "Only one class present in y_true.")
        return None
    return float(_sklearn_metrics().balanced_accuracy_score(ctx.y_true, ctx.y_pred))


def _is_binary_context(ctx: ClassificationContext) -> bool:
    if ctx.task_type == TaskType.BINARY_CLASSIFICATION:
        return True
    if ctx.task_type in _DOMAIN_CLS:
        labels = ctx.class_labels or list(np.unique(np.concatenate([ctx.y_true, ctx.y_pred])))
        return len(labels) <= 2
    return False


def _calc_precision(ctx: ClassificationContext) -> float | None:
    skm = _sklearn_metrics()
    if _is_binary_context(ctx):
        pos_label, _ = _resolve_binary_positive_index(
            ctx.y_true, ctx.class_labels, ctx.positive_label
        )
        return float(
            skm.precision_score(
                ctx.y_true, ctx.y_pred, pos_label=pos_label, zero_division=0
            )
        )
    avg = str(ctx.options.get("average", "weighted"))
    return float(skm.precision_score(ctx.y_true, ctx.y_pred, average=avg, zero_division=0))


def _calc_recall(ctx: ClassificationContext) -> float | None:
    skm = _sklearn_metrics()
    if _is_binary_context(ctx):
        pos_label, _ = _resolve_binary_positive_index(
            ctx.y_true, ctx.class_labels, ctx.positive_label
        )
        return float(
            skm.recall_score(ctx.y_true, ctx.y_pred, pos_label=pos_label, zero_division=0)
        )
    avg = str(ctx.options.get("average", "weighted"))
    return float(skm.recall_score(ctx.y_true, ctx.y_pred, average=avg, zero_division=0))


def _calc_f1(ctx: ClassificationContext) -> float | None:
    skm = _sklearn_metrics()
    if _is_binary_context(ctx):
        pos_label, _ = _resolve_binary_positive_index(
            ctx.y_true, ctx.class_labels, ctx.positive_label
        )
        return float(skm.f1_score(ctx.y_true, ctx.y_pred, pos_label=pos_label, zero_division=0))
    avg = str(ctx.options.get("average", "weighted"))
    return float(skm.f1_score(ctx.y_true, ctx.y_pred, average=avg, zero_division=0))


def _make_avg_scorer(metric_fn_name: str, average: str) -> MetricCalculator:
    def _score(ctx: ClassificationContext) -> float | None:
        skm = _sklearn_metrics()
        fn = getattr(skm, metric_fn_name)
        return float(fn(ctx.y_true, ctx.y_pred, average=average, zero_division=0))

    return _score


def _calc_specificity(ctx: ClassificationContext) -> float | None:
    if not _is_binary_context(ctx):
        _record_undefined(ctx, "specificity", "Specificity is defined only for binary tasks.")
        return None
    skm = _sklearn_metrics()
    pos_label, _ = _resolve_binary_positive_index(
        ctx.y_true, ctx.class_labels, ctx.positive_label
    )
    labels = (
        ctx.class_labels
        if len(ctx.class_labels) == 2
        else sorted(list(np.unique(np.concatenate([ctx.y_true, ctx.y_pred]))))
    )
    if len(labels) != 2 or pos_label not in labels:
        _record_undefined(
            ctx,
            "specificity",
            "Specificity requires exactly 2 distinct binary classes.",
        )
        return None
    neg_label = labels[1] if labels[0] == pos_label else labels[0]
    cm = skm.confusion_matrix(ctx.y_true, ctx.y_pred, labels=[neg_label, pos_label])
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    if tn + fp == 0:
        _record_undefined(ctx, "specificity", "No negative ground-truth samples (TN + FP == 0).")
        return None
    return float(tn / (tn + fp))


def _calc_mcc(ctx: ClassificationContext) -> float | None:
    return float(_sklearn_metrics().matthews_corrcoef(ctx.y_true, ctx.y_pred))


def _calc_cohen_kappa(ctx: ClassificationContext) -> float | None:
    if len(np.unique(ctx.y_true)) < 2 and len(np.unique(ctx.y_pred)) < 2:
        _record_undefined(
            ctx, "cohen_kappa", "Cohen's kappa is undefined when only one label is present."
        )
        return None
    val = float(_sklearn_metrics().cohen_kappa_score(ctx.y_true, ctx.y_pred))
    if np.isnan(val):
        _record_undefined(ctx, "cohen_kappa", "Cohen's kappa produced NaN for degenerate inputs.")
        return None
    return val


def _calc_roc_auc(ctx: ClassificationContext) -> float | None:
    skm = _sklearn_metrics()
    if _is_binary_context(ctx):
        pair = _binary_scores(ctx)
        if pair is None:
            _record_undefined(
                ctx,
                "roc_auc",
                "roc_auc requires probability predictions or decision_function scores.",
            )
            return None
        y_bin, scores = pair
        if len(np.unique(y_bin)) < 2:
            _record_undefined(ctx, "roc_auc", "roc_auc is undefined with only one class in y_true.")
            return None
        return float(skm.roc_auc_score(y_bin, scores))

    if ctx.task_type == TaskType.MULTILABEL_CLASSIFICATION:
        if ctx.y_proba is None:
            _record_undefined(ctx, "roc_auc", "Multilabel roc_auc requires probabilities.")
            return None
        try:
            return float(skm.roc_auc_score(ctx.y_true, ctx.y_proba, average="macro"))
        except ValueError as exc:
            _record_undefined(ctx, "roc_auc", f"Multilabel roc_auc undefined: {exc}")
            return None

    return _calc_roc_auc_ovr(ctx)


def _calc_roc_auc_multi(
    ctx: ClassificationContext, multi_class: str, metric_id: str
) -> float | None:
    if ctx.y_proba is None:
        _record_undefined(ctx, metric_id, f"{metric_id} requires probability predictions.")
        return None
    skm = _sklearn_metrics()
    labels = ctx.class_labels or sorted(list(np.unique(ctx.y_true)))
    if len(np.unique(ctx.y_true)) < 2:
        _record_undefined(ctx, metric_id, f"{metric_id} requires at least 2 classes in y_true.")
        return None
    try:
        return float(
            skm.roc_auc_score(
                ctx.y_true,
                ctx.y_proba,
                multi_class=multi_class,
                average="macro",
                labels=labels,
            )
        )
    except ValueError as exc:
        _record_undefined(ctx, metric_id, f"{metric_id} undefined: {exc}")
        return None


def _calc_roc_auc_ovr(ctx: ClassificationContext) -> float | None:
    return _calc_roc_auc_multi(ctx, "ovr", "roc_auc_ovr")


def _calc_roc_auc_ovo(ctx: ClassificationContext) -> float | None:
    return _calc_roc_auc_multi(ctx, "ovo", "roc_auc_ovo")


def _calc_pr_auc(ctx: ClassificationContext) -> float | None:
    pair = _binary_scores(ctx)
    if pair is None:
        _record_undefined(
            ctx,
            "pr_auc",
            "pr_auc / average_precision requires probability or decision_function scores.",
        )
        return None
    y_bin, scores = pair
    if len(np.unique(y_bin)) < 2:
        _record_undefined(ctx, "pr_auc", "pr_auc is undefined with only one class in y_true.")
        return None
    return float(_sklearn_metrics().average_precision_score(y_bin, scores))


def _calc_log_loss(ctx: ClassificationContext) -> float | None:
    if ctx.probability_summary is None or ctx.probability_summary.log_loss is None:
        _record_undefined(ctx, "log_loss", "log_loss requires valid probability predictions.")
        return None
    return ctx.probability_summary.log_loss


def _calc_brier_score(ctx: ClassificationContext) -> float | None:
    if ctx.probability_summary is None or ctx.probability_summary.brier_score is None:
        _record_undefined(ctx, "brier_score", "brier_score requires valid probability predictions.")
        return None
    return ctx.probability_summary.brier_score


def _calc_top_k_accuracy(ctx: ClassificationContext) -> float | None:
    if ctx.y_proba is None or ctx.y_proba.ndim != 2:
        _record_undefined(ctx, "top_k_accuracy", "top_k_accuracy requires 2D probability outputs.")
        return None
    k = int(ctx.options.get("top_k", 2))
    n_classes = ctx.y_proba.shape[1]
    if k < 1 or k >= n_classes:
        _record_undefined(
            ctx,
            "top_k_accuracy",
            f"top_k ({k}) must satisfy 1 <= k < n_classes ({n_classes}).",
        )
        return None
    labels = ctx.class_labels or sorted(list(np.unique(ctx.y_true)))
    try:
        return float(
            _sklearn_metrics().top_k_accuracy_score(
                ctx.y_true, ctx.y_proba, k=k, labels=labels
            )
        )
    except ValueError as exc:
        _record_undefined(ctx, "top_k_accuracy", f"top_k_accuracy undefined: {exc}")
        return None


def _calc_hamming_loss(ctx: ClassificationContext) -> float | None:
    return float(_sklearn_metrics().hamming_loss(ctx.y_true, ctx.y_pred))


def _calc_jaccard_macro(ctx: ClassificationContext) -> float | None:
    return float(
        _sklearn_metrics().jaccard_score(
            ctx.y_true, ctx.y_pred, average="macro", zero_division=0
        )
    )


def _calc_jaccard_micro(ctx: ClassificationContext) -> float | None:
    return float(
        _sklearn_metrics().jaccard_score(
            ctx.y_true, ctx.y_pred, average="micro", zero_division=0
        )
    )


_DOMAIN_CLS = (
    TaskType.IMAGE_CLASSIFICATION,
    TaskType.TEXT_CLASSIFICATION,
    TaskType.SENTIMENT_ANALYSIS,
)
_BIN_MULTI = (
    TaskType.BINARY_CLASSIFICATION,
    TaskType.MULTICLASS_CLASSIFICATION,
    *_DOMAIN_CLS,
)
_ALL_CLS = (
    TaskType.BINARY_CLASSIFICATION,
    TaskType.MULTICLASS_CLASSIFICATION,
    TaskType.MULTILABEL_CLASSIFICATION,
    *_DOMAIN_CLS,
)

BUILTIN_CLASSIFICATION_SPECS: tuple[tuple[MetricDefinition, MetricCalculator], ...] = (
    (
        MetricDefinition(
            metric_id="accuracy",
            display_name="Accuracy",
            description="Fraction of correctly classified samples.",
            supported_tasks=_BIN_MULTI,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_accuracy,
    ),
    (
        MetricDefinition(
            metric_id="exact_match",
            display_name="Exact Match Ratio",
            description="Multilabel subset accuracy where all labels must match exactly.",
            supported_tasks=(TaskType.MULTILABEL_CLASSIFICATION,),
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_accuracy,
    ),
    (
        MetricDefinition(
            metric_id="subset_accuracy",
            display_name="Subset Accuracy",
            description="Multilabel exact match accuracy.",
            supported_tasks=(TaskType.MULTILABEL_CLASSIFICATION,),
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_accuracy,
    ),
    (
        MetricDefinition(
            metric_id="balanced_accuracy",
            display_name="Balanced Accuracy",
            description="Macro-average of recall obtained on each class.",
            supported_tasks=_BIN_MULTI,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_balanced_accuracy,
    ),
    (
        MetricDefinition(
            metric_id="precision",
            display_name="Precision",
            description="Positive predictive value for binary or configured multiclass average.",
            supported_tasks=_BIN_MULTI,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_precision,
    ),
    (
        MetricDefinition(
            metric_id="recall",
            display_name="Recall",
            description="True positive rate / sensitivity.",
            supported_tasks=_BIN_MULTI,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_recall,
    ),
    (
        MetricDefinition(
            metric_id="f1",
            display_name="F1 Score",
            description="Harmonic mean of precision and recall.",
            supported_tasks=_BIN_MULTI,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_f1,
    ),
    (
        MetricDefinition(
            metric_id="precision_macro",
            display_name="Precision (Macro)",
            description="Unweighted mean precision across classes.",
            supported_tasks=_ALL_CLS,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _make_avg_scorer("precision_score", "macro"),
    ),
    (
        MetricDefinition(
            metric_id="precision_micro",
            display_name="Precision (Micro)",
            description="Globally aggregated precision across all samples and labels.",
            supported_tasks=_ALL_CLS,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _make_avg_scorer("precision_score", "micro"),
    ),
    (
        MetricDefinition(
            metric_id="precision_weighted",
            display_name="Precision (Weighted)",
            description="Support-weighted mean precision across classes.",
            supported_tasks=_BIN_MULTI,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _make_avg_scorer("precision_score", "weighted"),
    ),
    (
        MetricDefinition(
            metric_id="recall_macro",
            display_name="Recall (Macro)",
            description="Unweighted mean recall across classes.",
            supported_tasks=_ALL_CLS,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _make_avg_scorer("recall_score", "macro"),
    ),
    (
        MetricDefinition(
            metric_id="recall_micro",
            display_name="Recall (Micro)",
            description="Globally aggregated recall across all samples and labels.",
            supported_tasks=_ALL_CLS,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _make_avg_scorer("recall_score", "micro"),
    ),
    (
        MetricDefinition(
            metric_id="recall_weighted",
            display_name="Recall (Weighted)",
            description="Support-weighted mean recall across classes.",
            supported_tasks=_BIN_MULTI,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _make_avg_scorer("recall_score", "weighted"),
    ),
    (
        MetricDefinition(
            metric_id="f1_macro",
            display_name="F1 (Macro)",
            description="Unweighted mean F1 score across classes.",
            supported_tasks=_ALL_CLS,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _make_avg_scorer("f1_score", "macro"),
    ),
    (
        MetricDefinition(
            metric_id="f1_micro",
            display_name="F1 (Micro)",
            description="Globally aggregated F1 score.",
            supported_tasks=_ALL_CLS,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _make_avg_scorer("f1_score", "micro"),
    ),
    (
        MetricDefinition(
            metric_id="f1_weighted",
            display_name="F1 (Weighted)",
            description="Support-weighted mean F1 score across classes.",
            supported_tasks=_ALL_CLS,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _make_avg_scorer("f1_score", "weighted"),
    ),
    (
        MetricDefinition(
            metric_id="f1_samples",
            display_name="F1 (Samples)",
            description="Per-sample average F1 score for multilabel classification.",
            supported_tasks=(TaskType.MULTILABEL_CLASSIFICATION,),
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _make_avg_scorer("f1_score", "samples"),
    ),
    (
        MetricDefinition(
            metric_id="specificity",
            display_name="Specificity",
            description="True negative rate TN / (TN + FP) for binary classification.",
            supported_tasks=(TaskType.BINARY_CLASSIFICATION, *_DOMAIN_CLS),
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_specificity,
    ),
    (
        MetricDefinition(
            metric_id="mcc",
            display_name="Matthews Correlation Coefficient",
            description="Balanced correlation measure across confusion matrix entries.",
            supported_tasks=_BIN_MULTI,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_mcc,
    ),
    (
        MetricDefinition(
            metric_id="cohen_kappa",
            display_name="Cohen's Kappa",
            description="Inter-rater agreement corrected for chance agreement.",
            supported_tasks=_BIN_MULTI,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_cohen_kappa,
    ),
    (
        MetricDefinition(
            metric_id="roc_auc",
            display_name="ROC-AUC",
            description="Area under the Receiver Operating Characteristic curve.",
            supported_tasks=_ALL_CLS,
            required_prediction_type=PredictionType.PROBABILITIES,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_roc_auc,
    ),
    (
        MetricDefinition(
            metric_id="roc_auc_ovr",
            display_name="ROC-AUC (OvR)",
            description="Multiclass One-vs-Rest macro ROC-AUC.",
            supported_tasks=(TaskType.MULTICLASS_CLASSIFICATION, *_DOMAIN_CLS),
            required_prediction_type=PredictionType.PROBABILITIES,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_roc_auc_ovr,
    ),
    (
        MetricDefinition(
            metric_id="roc_auc_ovo",
            display_name="ROC-AUC (OvO)",
            description="Multiclass One-vs-One macro ROC-AUC.",
            supported_tasks=(TaskType.MULTICLASS_CLASSIFICATION, *_DOMAIN_CLS),
            required_prediction_type=PredictionType.PROBABILITIES,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_roc_auc_ovo,
    ),
    (
        MetricDefinition(
            metric_id="pr_auc",
            display_name="PR-AUC",
            description="Area under the Precision-Recall curve (Average Precision).",
            supported_tasks=(TaskType.BINARY_CLASSIFICATION, *_DOMAIN_CLS),
            required_prediction_type=PredictionType.PROBABILITIES,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_pr_auc,
    ),
    (
        MetricDefinition(
            metric_id="average_precision",
            display_name="Average Precision",
            description="Precision-Recall average precision score.",
            supported_tasks=(TaskType.BINARY_CLASSIFICATION, *_DOMAIN_CLS),
            required_prediction_type=PredictionType.PROBABILITIES,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_pr_auc,
    ),
    (
        MetricDefinition(
            metric_id="log_loss",
            display_name="Log Loss",
            description="Cross-entropy / logistic loss over predicted probabilities.",
            supported_tasks=_BIN_MULTI,
            required_prediction_type=PredictionType.PROBABILITIES,
            optimization_direction=OptimizationDirection.MINIMIZE,
        ),
        _calc_log_loss,
    ),
    (
        MetricDefinition(
            metric_id="brier_score",
            display_name="Brier Score",
            description="Mean squared error between predicted probabilities and true indicators.",
            supported_tasks=_BIN_MULTI,
            required_prediction_type=PredictionType.PROBABILITIES,
            optimization_direction=OptimizationDirection.MINIMIZE,
        ),
        _calc_brier_score,
    ),
    (
        MetricDefinition(
            metric_id="top_k_accuracy",
            display_name="Top-k Accuracy",
            description=(
                "Fraction of samples where true label is among top-k predicted probabilities."
            ),
            supported_tasks=(TaskType.MULTICLASS_CLASSIFICATION, *_DOMAIN_CLS),
            required_prediction_type=PredictionType.PROBABILITIES,
            optimization_direction=OptimizationDirection.MAXIMIZE,
            optional_inputs=("k",),
        ),
        _calc_top_k_accuracy,
    ),
    (
        MetricDefinition(
            metric_id="hamming_loss",
            display_name="Hamming Loss",
            description="Fraction of wrong labels to total labels in multilabel classification.",
            supported_tasks=(TaskType.MULTILABEL_CLASSIFICATION,),
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MINIMIZE,
        ),
        _calc_hamming_loss,
    ),
    (
        MetricDefinition(
            metric_id="jaccard_macro",
            display_name="Jaccard Score (Macro)",
            description="Macro-averaged Jaccard similarity coefficient.",
            supported_tasks=(TaskType.MULTILABEL_CLASSIFICATION,),
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_jaccard_macro,
    ),
    (
        MetricDefinition(
            metric_id="jaccard_micro",
            display_name="Jaccard Score (Micro)",
            description="Micro-averaged Jaccard similarity coefficient.",
            supported_tasks=(TaskType.MULTILABEL_CLASSIFICATION,),
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_jaccard_micro,
    ),
)


def build_confusion_matrix(
    y_true: npt.NDArray[Any],
    y_pred: npt.NDArray[Any],
    *,
    labels: list[Any],
    normalize: str | None = None,
) -> ConfusionMatrixResult:
    """Compute raw and optional normalized confusion matrix for binary/multiclass tasks."""
    skm = _sklearn_metrics()
    if normalize not in (None, "true", "pred", "all"):
        raise EvaluationError(
            f"Unsupported confusion matrix normalization '{normalize}'. "
            "Expected None, 'true', 'pred', or 'all'."
        )
    raw_cm = skm.confusion_matrix(y_true, y_pred, labels=labels)
    matrix_int = [[int(val) for val in row] for row in raw_cm]
    normalized_matrix: list[list[float]] | None = None
    if normalize is not None:
        norm_cm = skm.confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
        normalized_matrix = [[float(val) for val in row] for row in norm_cm]

    return ConfusionMatrixResult(
        labels=labels,
        matrix=matrix_int,
        normalized_matrix=normalized_matrix,
        normalization=normalize,
    )


def resolve_classification_labels(
    y_true: npt.NDArray[Any],
    y_pred: npt.NDArray[Any],
    model_labels: list[Any],
    config: EvaluationConfig,
) -> list[Any]:
    """Determine canonical sorted class label list without dropping missing classes."""
    if config.task_type == TaskType.MULTILABEL_CLASSIFICATION:
        return list(range(y_true.shape[1])) if y_true.ndim == 2 else []
    if model_labels:
        labels = list(model_labels)
        for val in np.unique(np.concatenate([y_true, y_pred])):
            py_val = val.item() if hasattr(val, "item") else val
            if py_val not in labels:
                labels.append(py_val)
        return labels
    combined = np.unique(np.concatenate([y_true, y_pred]))
    return [item.item() if hasattr(item, "item") else item for item in combined]


__all__ = [
    "BUILTIN_CLASSIFICATION_SPECS",
    "ClassificationContext",
    "build_confusion_matrix",
    "resolve_classification_labels",
]
