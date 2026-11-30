"""Integration tests for EvaluationEngine, MetricRegistry, and Phase 3 adapters."""

from __future__ import annotations

import json
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import LinearSVC

from metriva.adapters import BaseModelAdapter, create_default_registry
from metriva.adapters.capabilities import ModelCapabilities
from metriva.core import AuditResult, AuditStatus, DatasetMetadata, EvaluationConfig, TaskType
from metriva.core.enums import FrameworkType
from metriva.core.exceptions import DatasetError, ValidationError
from metriva.core.models import ModelMetadata
from metriva.evaluation import (
    EvaluationEngine,
    EvaluationError,
    EvaluationResult,
    MetricDefinition,
    MetricRegistrationError,
    MetricRegistry,
    OptimizationDirection,
    PredictionType,
    create_default_metric_registry,
)


@pytest.mark.integration
def test_evaluation_engine_with_real_sklearn_classifier_and_json_roundtrip() -> None:
    """Verify end-to-end binary evaluation through SklearnAdapter with DataFrame inputs."""
    rng = np.random.default_rng(42)
    X_train = pd.DataFrame(rng.normal(size=(60, 3)), columns=["f1", "f2", "f3"])
    y_train = pd.Series((X_train["f1"] + 0.5 * X_train["f2"] > 0).astype(int), name="target")
    X_test = pd.DataFrame(rng.normal(size=(30, 3)), columns=["f1", "f2", "f3"])
    y_test = pd.Series((X_test["f1"] + 0.5 * X_test["f2"] > 0).astype(int), name="target")
    X_test_copy = X_test.copy(deep=True)
    y_test_copy = y_test.copy(deep=True)

    clf = LogisticRegression(random_state=42).fit(X_train, y_train)
    adapter = create_default_registry().get_adapter(clf)

    config = EvaluationConfig(
        task_type=TaskType.BINARY_CLASSIFICATION,
        primary_metric="roc_auc",
        additional_metrics=["accuracy", "f1", "log_loss", "brier_score"],
        target_column="target",
        positive_label=1,
    )
    dataset_meta = DatasetMetadata(
        dataset_name="synthetic_cls_test",
        row_count=len(X_test),
        feature_count=3,
        target_column="target",
        feature_names=["f1", "f2", "f3"],
    )

    result = EvaluationEngine().evaluate(
        adapter=adapter,
        X_test=X_test,
        y_test=y_test,
        config=config,
        dataset_metadata=dataset_meta,
    )

    assert result.sample_count == 30
    assert result.excluded_sample_count == 0
    assert result.evaluated_at.tzinfo is not None
    assert result.duration_seconds >= 0.0
    assert result.metrics["accuracy"] is not None and result.metrics["accuracy"] > 0.8
    assert result.metrics["roc_auc"] is not None and result.metrics["roc_auc"] > 0.85
    assert result.confusion_matrix is not None
    assert result.probability_summary is not None and result.probability_summary.available

    # Original inputs must remain completely unmodified.
    pd.testing.assert_frame_equal(X_test, X_test_copy)
    pd.testing.assert_series_equal(y_test, y_test_copy)

    # Standards-compliant JSON round-trip (no NaN/Infinity).
    json_str = result.model_dump_json()
    json.loads(json_str, parse_constant=lambda val: pytest.fail(f"Invalid JSON constant: {val}"))
    restored = EvaluationResult.model_validate_json(json_str)
    assert restored.evaluation_id == result.evaluation_id
    assert restored.metrics == result.metrics

    # Compatible with Phase 2 AuditResult.
    audit_res = AuditResult(
        model=result.model_metadata or adapter.inspect_metadata(),
        dataset=dataset_meta,
        task_type=result.task_type,
        metrics=result.to_audit_result_metrics(),
        status=AuditStatus.COMPLETED,
        started_at=result.evaluated_at,
        completed_at=result.evaluated_at,
    )
    assert audit_res.metrics == result.to_audit_result_metrics()


@pytest.mark.integration
def test_evaluation_engine_with_real_sklearn_regressor_and_clustering() -> None:
    """Verify real SklearnAdapter regression and clustering evaluations."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 2))
    y_reg = 3.0 * X[:, 0] - 2.0 * X[:, 1] + 1.0

    reg = LinearRegression().fit(X, y_reg)
    registry = create_default_registry()
    reg_adapter = registry.get_adapter(reg)
    reg_cfg = EvaluationConfig(
        task_type=TaskType.REGRESSION,
        primary_metric="rmse",
        additional_metrics=["mae", "r2", "explained_variance"],
    )
    reg_result = EvaluationEngine().evaluate(
        adapter=reg_adapter, X_test=X, y_test=y_reg, config=reg_cfg
    )
    assert reg_result.metrics["rmse"] == pytest.approx(0.0, abs=1e-10)
    assert reg_result.metrics["r2"] == pytest.approx(1.0)

    # LinearSVC supports decision_function but not predict_proba.
    y_cls = (X[:, 0] > 0).astype(int)
    svc = LinearSVC(random_state=7).fit(X, y_cls)
    svc_adapter = registry.get_adapter(svc)
    svc_cfg = EvaluationConfig(
        task_type=TaskType.BINARY_CLASSIFICATION,
        primary_metric="accuracy",
        additional_metrics=["roc_auc", "log_loss"],
    )
    svc_result = EvaluationEngine().evaluate(
        adapter=svc_adapter, X_test=X, y_test=y_cls, config=svc_cfg
    )
    assert svc_result.metrics["roc_auc"] is not None
    assert svc_result.metrics["log_loss"] is None
    assert svc_result.probability_summary is not None
    assert svc_result.probability_summary.available is False

    # Clustering via KMeans + SklearnAdapter without y_test.
    kmeans = KMeans(n_clusters=2, n_init=10, random_state=7).fit(X)
    km_adapter = registry.get_adapter(kmeans)
    km_cfg = EvaluationConfig(
        task_type=TaskType.CLUSTERING,
        primary_metric="silhouette",
        additional_metrics=["calinski_harabasz", "davies_bouldin"],
    )
    km_result = EvaluationEngine().evaluate(adapter=km_adapter, X_test=X, config=km_cfg)
    assert km_result.metrics["silhouette"] is not None


@pytest.mark.integration
def test_metric_registry_extensibility_and_duplicate_guards() -> None:
    """Verify MetricRegistry duplicate rejection, overwrite, and custom metric execution."""
    registry = create_default_metric_registry()
    assert registry.has("accuracy")
    assert registry.is_compatible("rmse", TaskType.REGRESSION)
    assert not registry.is_compatible("rmse", TaskType.BINARY_CLASSIFICATION)

    custom_def = MetricDefinition(
        metric_id="mean_bias",
        display_name="Mean Bias",
        description="Mean signed prediction residual.",
        supported_tasks=(TaskType.REGRESSION,),
        required_prediction_type=PredictionType.PREDICTIONS,
        optimization_direction=OptimizationDirection.NONE,
    )
    registry.register(custom_def, lambda ctx: float(np.mean(ctx.y_pred - ctx.y_true)))

    with pytest.raises(MetricRegistrationError):
        registry.register(custom_def, lambda ctx: 0.0)

    registry.register(
        custom_def,
        lambda ctx: float(np.mean(ctx.y_pred - ctx.y_true)),
        overwrite=True,
    )

    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([1.0, 2.0, 3.0])
    reg = LinearRegression().fit(X, y)
    adapter = create_default_registry().get_adapter(reg)
    cfg = EvaluationConfig(
        task_type=TaskType.REGRESSION,
        primary_metric="mean_bias",
        custom_metrics=["mean_bias"],
    )
    res = EvaluationEngine(metric_registry=registry).evaluate(
        adapter=adapter, X_test=X, y_test=y, config=cfg
    )
    assert res.metrics["mean_bias"] == pytest.approx(0.0, abs=1e-10)
    assert isinstance(MetricRegistry(), MetricRegistry)


@pytest.mark.integration
def test_evaluation_engine_error_conditions() -> None:
    """Verify missing targets, sample mismatches, task mismatches, and bad predictions fail."""
    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]])
    y = np.array([0, 1, 0, 1])
    clf = LogisticRegression(random_state=42).fit(X, y)
    adapter = create_default_registry().get_adapter(clf)
    engine = EvaluationEngine()

    # Missing y_test for supervised classification.
    with pytest.raises(ValidationError):
        engine.evaluate(
            adapter=adapter,
            X_test=X,
            y_test=None,
            config=EvaluationConfig(
                task_type=TaskType.BINARY_CLASSIFICATION, primary_metric="accuracy"
            ),
        )

    # Sample count mismatch.
    with pytest.raises(DatasetError):
        engine.evaluate(
            adapter=adapter,
            X_test=X,
            y_test=np.array([0, 1]),
            config=EvaluationConfig(
                task_type=TaskType.BINARY_CLASSIFICATION, primary_metric="accuracy"
            ),
        )

    # Task type mismatch with model metadata.
    with pytest.raises(ValidationError):
        engine.evaluate(
            adapter=adapter,
            X_test=X,
            y_test=y,
            config=EvaluationConfig(task_type=TaskType.REGRESSION, primary_metric="rmse"),
        )

    # Adapter prediction shape mismatch / runtime error.
    class _BrokenAdapter(BaseModelAdapter):
        framework: ClassVar[FrameworkType] = FrameworkType.CUSTOM
        adapter_name: ClassVar[str] = "broken"

        @classmethod
        def can_handle(cls, model: Any) -> bool:
            return True

        def get_capabilities(self) -> ModelCapabilities:
            return ModelCapabilities(predict=True, metadata_inspection=True)

        def inspect_metadata(self) -> ModelMetadata:
            return ModelMetadata(model_name="broken", framework=self.framework)

        def predict(self, inputs: Any) -> Any:
            return np.array([0])  # Wrong length!

    with pytest.raises(EvaluationError):
        engine.evaluate(
            adapter=_BrokenAdapter(object()),
            X_test=X,
            y_test=y,
            config=EvaluationConfig(
                task_type=TaskType.BINARY_CLASSIFICATION, primary_metric="accuracy"
            ),
        )
