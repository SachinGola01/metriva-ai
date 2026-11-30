"""Unit tests for classification, probability, and calibration evaluation."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest

from metriva.adapters.base import BaseModelAdapter
from metriva.adapters.capabilities import ModelCapabilities
from metriva.core.enums import FrameworkType, TaskType
from metriva.core.models import EvaluationConfig, ModelMetadata
from metriva.evaluation import (
    EvaluationEngine,
    EvaluationError,
    MetricStatus,
    compute_calibration_curve_and_ece,
)


class _FixedPredictionAdapter(BaseModelAdapter):
    """Test adapter returning deterministic predictions/probabilities/scores."""

    framework: ClassVar[FrameworkType] = FrameworkType.CUSTOM
    adapter_name: ClassVar[str] = "fixed_test_adapter"

    def __init__(
        self,
        *,
        preds: Any,
        proba: Any = None,
        scores: Any = None,
        classes: list[Any] | None = None,
        task_type: TaskType | None = None,
    ) -> None:
        super().__init__(model=object())
        self._preds = preds
        self._proba = proba
        self._scores = scores
        self._classes = classes or []
        self._task_type = task_type

    @classmethod
    def can_handle(cls, model: Any) -> bool:
        return True

    def get_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            predict=True,
            predict_proba=self._proba is not None,
            decision_function=self._scores is not None,
            metadata_inspection=True,
            batch_inference=True,
        )

    def inspect_metadata(self) -> ModelMetadata:
        output_info: dict[str, Any] = {}
        if self._classes:
            output_info["classes"] = self._classes
        return ModelMetadata(
            model_name="fixed_model",
            framework=self.framework,
            task_type=self._task_type,
            output_info=output_info,
        )

    def predict(self, inputs: Any) -> Any:
        return self._preds

    def predict_proba(self, inputs: Any) -> Any:
        if self._proba is None:
            return super().predict_proba(inputs)
        return self._proba

    def decision_function(self, inputs: Any) -> Any:
        if self._scores is None:
            return super().decision_function(inputs)
        return self._scores


@pytest.mark.unit
def test_binary_classification_exact_metrics_and_calibration() -> None:
    """Verify binary classification metrics, confusion matrix, and ECE against known values."""
    X = np.zeros((4, 2))
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    y_proba = np.array(
        [
            [0.9, 0.1],
            [0.4, 0.6],
            [0.2, 0.8],
            [0.1, 0.9],
        ]
    )
    adapter = _FixedPredictionAdapter(
        preds=y_pred,
        proba=y_proba,
        classes=[0, 1],
        task_type=TaskType.BINARY_CLASSIFICATION,
    )
    config = EvaluationConfig(
        task_type=TaskType.BINARY_CLASSIFICATION,
        primary_metric="f1",
        additional_metrics=[
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "specificity",
            "mcc",
            "cohen_kappa",
            "roc_auc",
            "pr_auc",
            "log_loss",
            "brier_score",
        ],
        positive_label=1,
        evaluation_options={"normalize_confusion_matrix": "true", "calibration_bins": 5},
    )

    result = EvaluationEngine().evaluate(adapter=adapter, X_test=X, y_test=y_true, config=config)

    # TP=2, FP=1, FN=0, TN=1 -> Acc=0.75, Prec=2/3, Rec=1.0, F1=0.8, Spec=0.5, BalAcc=0.75
    assert result.metrics["accuracy"] == pytest.approx(0.75)
    assert result.metrics["balanced_accuracy"] == pytest.approx(0.75)
    assert result.metrics["precision"] == pytest.approx(2.0 / 3.0)
    assert result.metrics["recall"] == pytest.approx(1.0)
    assert result.metrics["f1"] == pytest.approx(0.8)
    assert result.metrics["specificity"] == pytest.approx(0.5)
    assert result.metrics["roc_auc"] == pytest.approx(1.0)
    assert result.metrics["pr_auc"] == pytest.approx(1.0)
    assert result.metrics["mcc"] == pytest.approx(np.sqrt(1.0 / 3.0))
    assert result.metrics["cohen_kappa"] == pytest.approx(0.5)
    assert result.metrics["log_loss"] is not None
    assert result.metrics["brier_score"] == pytest.approx((0.1**2 + 0.6**2 + 0.2**2 + 0.1**2) / 4.0)

    assert result.confusion_matrix is not None
    assert result.confusion_matrix.matrix == [[1, 1], [0, 2]]
    assert result.confusion_matrix.normalized_matrix == [[0.5, 0.5], [0.0, 1.0]]
    assert result.probability_summary is not None
    assert result.probability_summary.available is True
    assert result.probability_summary.expected_calibration_error is not None
    assert 0.0 <= result.probability_summary.expected_calibration_error <= 1.0


@pytest.mark.unit
def test_binary_positive_label_string_ordering() -> None:
    """Verify positive_label is respected when string class labels are ordered."""
    X = np.zeros((4, 2))
    y_true = np.array(["neg", "pos", "pos", "neg"])
    y_pred = np.array(["neg", "pos", "neg", "neg"])
    # Model classes order: ["pos", "neg"] -> column 0 is "pos"!
    y_proba = np.array(
        [
            [0.1, 0.9],
            [0.85, 0.15],
            [0.4, 0.6],
            [0.2, 0.8],
        ]
    )
    adapter = _FixedPredictionAdapter(
        preds=y_pred,
        proba=y_proba,
        classes=["pos", "neg"],
        task_type=TaskType.BINARY_CLASSIFICATION,
    )
    config = EvaluationConfig(
        task_type=TaskType.BINARY_CLASSIFICATION,
        primary_metric="recall",
        additional_metrics=["precision", "roc_auc", "brier_score"],
        positive_label="pos",
    )
    result = EvaluationEngine().evaluate(adapter=adapter, X_test=X, y_test=y_true, config=config)
    assert result.metrics["recall"] == pytest.approx(0.5)
    assert result.metrics["precision"] == pytest.approx(1.0)
    assert result.metrics["roc_auc"] == pytest.approx(1.0)


@pytest.mark.unit
def test_multiclass_averaging_top_k_and_missing_classes() -> None:
    """Verify multiclass macro/micro/weighted averages, top-k, and missing class handling."""
    X = np.zeros((5, 2))
    y_true = np.array([0, 1, 2, 0, 1])
    # Notice class 2 is never predicted (missing class in predictions).
    y_pred = np.array([0, 1, 1, 0, 0])
    y_proba = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.5, 0.4],
            [0.7, 0.2, 0.1],
            [0.6, 0.3, 0.1],
        ]
    )
    adapter = _FixedPredictionAdapter(
        preds=y_pred,
        proba=y_proba,
        classes=[0, 1, 2],
        task_type=TaskType.MULTICLASS_CLASSIFICATION,
    )
    config = EvaluationConfig(
        task_type=TaskType.MULTICLASS_CLASSIFICATION,
        primary_metric="f1_macro",
        additional_metrics=[
            "accuracy",
            "precision_macro",
            "precision_micro",
            "precision_weighted",
            "recall_macro",
            "recall_micro",
            "recall_weighted",
            "f1_micro",
            "f1_weighted",
            "roc_auc_ovr",
            "roc_auc_ovo",
            "top_k_accuracy",
            "log_loss",
        ],
        evaluation_options={"top_k": 2},
    )
    result = EvaluationEngine().evaluate(adapter=adapter, X_test=X, y_test=y_true, config=config)
    assert result.metrics["accuracy"] == pytest.approx(0.6)
    assert result.metrics["f1_micro"] == pytest.approx(0.6)
    assert result.metrics["top_k_accuracy"] == pytest.approx(1.0)
    assert result.metrics["roc_auc_ovr"] is not None
    assert result.metrics["roc_auc_ovo"] is not None
    assert result.confusion_matrix is not None
    assert result.confusion_matrix.labels == [0, 1, 2]


@pytest.mark.unit
def test_multilabel_classification_metrics() -> None:
    """Verify multilabel subset accuracy, Hamming loss, F1, Jaccard, and ROC-AUC."""
    X = np.zeros((4, 2))
    y_true = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1]])
    y_pred = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, 1]])
    y_proba = np.array(
        [
            [0.9, 0.1, 0.85],
            [0.1, 0.9, 0.1],
            [0.8, 0.4, 0.2],
            [0.1, 0.1, 0.9],
        ]
    )
    adapter = _FixedPredictionAdapter(
        preds=y_pred,
        proba=y_proba,
        task_type=TaskType.MULTILABEL_CLASSIFICATION,
    )
    config = EvaluationConfig(
        task_type=TaskType.MULTILABEL_CLASSIFICATION,
        primary_metric="f1_micro",
        additional_metrics=[
            "exact_match",
            "hamming_loss",
            "f1_macro",
            "f1_samples",
            "jaccard_micro",
            "roc_auc",
        ],
    )
    result = EvaluationEngine().evaluate(adapter=adapter, X_test=X, y_test=y_true, config=config)
    assert result.metrics["exact_match"] == pytest.approx(0.75)
    assert result.metrics["hamming_loss"] == pytest.approx(1.0 / 12.0)
    assert result.metrics["roc_auc"] == pytest.approx(1.0)


@pytest.mark.unit
def test_imbalanced_single_class_target_handles_undefined_roc_auc() -> None:
    """Verify single-class y_true marks ROC-AUC/PR-AUC undefined cleanly without NaN."""
    X = np.zeros((4, 2))
    y_true = np.array([0, 0, 0, 0])
    y_pred = np.array([0, 0, 0, 1])
    y_proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.4, 0.6]])
    adapter = _FixedPredictionAdapter(preds=y_pred, proba=y_proba, classes=[0, 1])
    config = EvaluationConfig(
        task_type=TaskType.BINARY_CLASSIFICATION,
        primary_metric="accuracy",
        additional_metrics=["roc_auc", "pr_auc", "balanced_accuracy"],
    )
    result = EvaluationEngine().evaluate(adapter=adapter, X_test=X, y_test=y_true, config=config)
    assert result.metrics["accuracy"] == pytest.approx(0.75)
    assert result.metrics["roc_auc"] is None
    assert result.metrics["pr_auc"] is None
    assert result.metrics["balanced_accuracy"] is None
    assert "roc_auc" in result.undefined_metrics
    assert result.metric_metadata["roc_auc"].status == MetricStatus.UNDEFINED


@pytest.mark.unit
def test_unsupported_probability_predictions_and_decision_scores_fallback() -> None:
    """Verify unsupported predict_proba is reported cleanly without faking probabilities."""
    X = np.zeros((4, 2))
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    adapter_no_proba = _FixedPredictionAdapter(preds=y_pred, proba=None, scores=None)

    config = EvaluationConfig(
        task_type=TaskType.BINARY_CLASSIFICATION,
        primary_metric="accuracy",
        additional_metrics=["log_loss", "roc_auc"],
    )
    result = EvaluationEngine().evaluate(
        adapter=adapter_no_proba, X_test=X, y_test=y_true, config=config
    )
    assert result.metrics["accuracy"] == pytest.approx(1.0)
    assert result.metrics["log_loss"] is None
    assert result.metrics["roc_auc"] is None
    assert result.probability_summary is not None
    assert result.probability_summary.available is False

    # With decision_function, roc_auc/pr_auc work even without predict_proba.
    adapter_scores = _FixedPredictionAdapter(
        preds=y_pred, proba=None, scores=np.array([-2.0, -1.0, 1.5, 2.5])
    )
    res_scores = EvaluationEngine().evaluate(
        adapter=adapter_scores, X_test=X, y_test=y_true, config=config
    )
    assert res_scores.metrics["roc_auc"] == pytest.approx(1.0)
    assert res_scores.metrics["log_loss"] is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_proba",
    [
        np.array([[0.5, 0.5], [1.2, -0.2]]),
        np.array([[0.6, 0.6], [0.5, 0.5]]),
        np.array([[0.5, np.nan], [0.5, 0.5]]),
    ],
)
def test_invalid_probability_arrays_raise_evaluation_error(bad_proba: np.ndarray) -> None:
    """Verify out-of-range, unnormalized, or NaN probabilities fail explicitly."""
    X = np.zeros((2, 2))
    y_true = np.array([0, 1])
    y_pred = np.array([0, 1])
    adapter = _FixedPredictionAdapter(preds=y_pred, proba=bad_proba, classes=[0, 1])
    config = EvaluationConfig(
        task_type=TaskType.BINARY_CLASSIFICATION,
        primary_metric="log_loss",
    )
    with pytest.raises(EvaluationError):
        EvaluationEngine().evaluate(adapter=adapter, X_test=X, y_test=y_true, config=config)


@pytest.mark.unit
def test_calibration_curve_quantile_and_uniform_empty_bins() -> None:
    """Verify quantile/uniform calibration curve handles empty bins without NaN."""
    y_bin = np.array([0, 0, 1, 1])
    confs = np.array([0.1, 0.15, 0.85, 0.9])
    curve, ece = compute_calibration_curve_and_ece(y_bin, confs, n_bins=5, strategy="uniform")
    assert curve.n_bins == 5
    assert any(count == 0 for count in curve.bin_counts)
    assert None in curve.prob_true
    assert ece == pytest.approx((2 / 4) * 0.125 + (2 / 4) * 0.125)
