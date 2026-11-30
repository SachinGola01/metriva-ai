"""Unit tests for regression evaluation metrics and edge cases."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest

from metriva.adapters.base import BaseModelAdapter
from metriva.adapters.capabilities import ModelCapabilities
from metriva.core.enums import FrameworkType, TaskType
from metriva.core.exceptions import DatasetError
from metriva.core.models import EvaluationConfig, ModelMetadata
from metriva.evaluation import EvaluationEngine, EvaluationError, MissingValuePolicy


class _RegressionAdapter(BaseModelAdapter):
    framework: ClassVar[FrameworkType] = FrameworkType.CUSTOM
    adapter_name: ClassVar[str] = "reg_test_adapter"

    def __init__(self, preds: Any) -> None:
        super().__init__(model=object())
        self._preds = preds

    @classmethod
    def can_handle(cls, model: Any) -> bool:
        return True

    def get_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(predict=True, metadata_inspection=True)

    def inspect_metadata(self) -> ModelMetadata:
        return ModelMetadata(
            model_name="reg_model",
            framework=self.framework,
            task_type=TaskType.REGRESSION,
        )

    def predict(self, inputs: Any) -> Any:
        return self._preds


@pytest.mark.unit
def test_regression_core_and_extended_metrics() -> None:
    """Verify MAE, MSE, RMSE, R2, Explained Variance, MedAE, MaxError, MAPE, MSLE, MASE."""
    X = np.zeros((4, 2))
    y_true = np.array([2.0, 4.0, 6.0, 8.0])
    y_pred = np.array([2.0, 5.0, 5.0, 10.0])
    # Errors: [0, -1, 1, -2] -> abs=[0,1,1,2] MAE=1.0, sq=[0,1,1,4] MSE=1.5, RMSE=sqrt(1.5)
    adapter = _RegressionAdapter(y_pred)
    config = EvaluationConfig(
        task_type=TaskType.REGRESSION,
        primary_metric="rmse",
        additional_metrics=[
            "mae",
            "mse",
            "r2",
            "explained_variance",
            "medae",
            "max_error",
            "mape",
            "smape",
            "msle",
            "mase",
        ],
        evaluation_options={"y_train": [1.0, 2.0, 3.0, 4.0]},
    )

    result = EvaluationEngine().evaluate(adapter=adapter, X_test=X, y_test=y_true, config=config)
    assert result.metrics["mae"] == pytest.approx(1.0)
    assert result.metrics["mse"] == pytest.approx(1.5)
    assert result.metrics["rmse"] == pytest.approx(np.sqrt(1.5))
    assert result.metrics["medae"] == pytest.approx(1.0)
    assert result.metrics["max_error"] == pytest.approx(2.0)
    assert result.metrics["r2"] == pytest.approx(1.0 - (6.0 / 20.0))
    expected_ev = 1.0 - (np.var([0, -1, 1, -2]) / np.var(y_true))
    assert result.metrics["explained_variance"] == pytest.approx(expected_ev)
    assert result.metrics["mape"] == pytest.approx((0.0 + 0.25 + 1.0 / 6.0 + 0.25) / 4.0)
    assert result.metrics["msle"] is not None
    assert result.metrics["mase"] == pytest.approx(1.0)


@pytest.mark.unit
def test_regression_zero_targets_negative_msle_and_missing_mase_ref() -> None:
    """Verify domain restrictions for MAPE (zero targets), MSLE (negatives), and MASE."""
    X = np.zeros((3, 2))
    y_true = np.array([0.0, -2.0, 4.0])
    y_pred = np.array([1.0, -1.0, 4.0])
    adapter = _RegressionAdapter(y_pred)
    config = EvaluationConfig(
        task_type=TaskType.REGRESSION,
        primary_metric="mae",
        additional_metrics=["mape", "msle", "mase"],
    )
    result = EvaluationEngine().evaluate(adapter=adapter, X_test=X, y_test=y_true, config=config)
    assert result.metrics["mae"] == pytest.approx(2.0 / 3.0)
    assert result.metrics["mape"] is None
    assert result.metrics["msle"] is None
    assert result.metrics["mase"] is None
    assert "mape" in result.undefined_metrics
    assert "msle" in result.undefined_metrics
    assert "mase" in result.undefined_metrics

    # Explicit ignore_zeros policy for MAPE computes over non-zero entries with warning.
    cfg_ignore = EvaluationConfig(
        task_type=TaskType.REGRESSION,
        primary_metric="mape",
        evaluation_options={"mape_zero_policy": "ignore_zeros"},
    )
    res_ignore = EvaluationEngine().evaluate(
        adapter=adapter, X_test=X, y_test=y_true, config=cfg_ignore
    )
    assert res_ignore.metrics["mape"] == pytest.approx(0.25)
    assert any("mape" in w for w in res_ignore.warnings)


@pytest.mark.unit
def test_multi_output_regression_and_shape_mismatches() -> None:
    """Verify multi-output regression aggregation and shape mismatch errors."""
    X = np.zeros((3, 2))
    y_true = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    y_pred = np.array([[1.0, 3.0], [3.0, 5.0], [5.0, 7.0]])
    adapter = _RegressionAdapter(y_pred)
    config = EvaluationConfig(
        task_type=TaskType.REGRESSION,
        primary_metric="mae",
        additional_metrics=["mse", "r2", "max_error"],
    )
    result = EvaluationEngine().evaluate(adapter=adapter, X_test=X, y_test=y_true, config=config)
    assert result.metrics["mae"] == pytest.approx(0.5)
    assert result.metrics["mse"] == pytest.approx(0.5)
    assert result.metrics["max_error"] is None

    # Shape mismatch must raise EvaluationError.
    bad_adapter = _RegressionAdapter(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(EvaluationError):
        EvaluationEngine().evaluate(adapter=bad_adapter, X_test=X, y_test=y_true, config=config)


@pytest.mark.unit
def test_regression_invalid_numeric_predictions_and_missing_value_policies() -> None:
    """Verify NaN/Inf predictions fail and missing targets follow explicit policy."""
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    y_true = np.array([1.0, 2.0, 3.0])

    nan_adapter = _RegressionAdapter(np.array([1.0, np.nan, 3.0]))
    config = EvaluationConfig(task_type=TaskType.REGRESSION, primary_metric="rmse")
    with pytest.raises(EvaluationError):
        EvaluationEngine().evaluate(adapter=nan_adapter, X_test=X, y_test=y_true, config=config)

    inf_adapter = _RegressionAdapter(np.array([1.0, np.inf, 3.0]))
    with pytest.raises(EvaluationError):
        EvaluationEngine().evaluate(adapter=inf_adapter, X_test=X, y_test=y_true, config=config)

    # Missing target value raises under default policy.
    y_missing = np.array([1.0, np.nan, 3.0])
    good_adapter = _RegressionAdapter(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(DatasetError):
        EvaluationEngine().evaluate(adapter=good_adapter, X_test=X, y_test=y_missing, config=config)

    # Explicit drop policy slices cleanly without mutating original arrays.
    class _DynamicRegAdapter(_RegressionAdapter):
        def predict(self, inputs: Any) -> Any:
            return np.asarray(inputs)[:, 0]

    cfg_drop = EvaluationConfig(
        task_type=TaskType.REGRESSION,
        primary_metric="mae",
        evaluation_options={"missing_value_policy": MissingValuePolicy.DROP_EXPLICIT.value},
    )
    res_drop = EvaluationEngine().evaluate(
        adapter=_DynamicRegAdapter(None), X_test=X, y_test=y_missing, config=cfg_drop
    )
    assert res_drop.sample_count == 2
    assert res_drop.excluded_sample_count == 1
    assert res_drop.metrics["mae"] == pytest.approx(1.0)
    assert np.isnan(y_missing[1])
